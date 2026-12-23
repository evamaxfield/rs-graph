"""Creating and removing the AWS resources a full run needs: the run bucket, the two IAM roles,
the alert topic and budget, the idle alarm and the orchestrator itself.

Everything here is called only by `full_run.py launch` and `full_run.py teardown`, and only
after a person has reviewed the plan that `plan_steps` prints (`launch` without `--confirm`
prints that plan and calls nothing). The policy documents are plain functions that return
dictionaries, so they can be read and tested without AWS.

The two roles are narrow on purpose:
- the **worker** role (fetch and scoring servers) can read the three paper buckets and read and
  write the run bucket, and nothing else;
- the **orchestrator** role has the same S3 access, plus: reading the run's keys in Parameter
  Store, launching servers that carry the worker role and the run's tags, terminating only
  servers carrying those tags, and publishing to the run's alert topic.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from . import aws, run_secrets
from .run_store import RunStore

###############################################################################

REGION = aws.REGION
PAPER_BUCKETS = ("arxiv", "biorxiv-src-monthly", "medrxiv-src-monthly")
TOPIC_NAME = "rsg-fullrun-alerts"
BUDGET_NAME = "rsg-fullrun-cap"
IDLE_ALARM_NAME = "rsg-fullrun-orchestrator-idle"
ORCHESTRATOR_INSTANCE_TYPE = "m7i.large"
# Budget emails go out at these shares of the cap
BUDGET_ALERT_PERCENTS = (60, 100)
# The orchestrator idles at about 1% CPU between lookups, so a day-long mean under 0.3% means
# it is stuck. Six hours of 5-minute periods.
IDLE_CPU_PERCENT = 0.3
IDLE_PERIODS = 72
ROLE_NAMES = {
    aws.WORKER_PROFILE: "worker",
    aws.ORCHESTRATOR_PROFILE: "orchestrator",
}

###############################################################################
# Policy documents


def _bucket_arns(bucket: str) -> list[str]:
    return [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"]


def trust_policy() -> dict[str, Any]:
    """Return the policy that lets EC2 servers use a role."""
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "ec2.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }


def worker_policy(run_bucket: str, account_id: str) -> dict[str, Any]:
    """Return what a fetch or scoring server may do.

    It reads papers, uses the run bucket, and reads the two deploy keys it clones the code
    with (and nothing else in Parameter Store).
    """
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "ReadPaperBuckets",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:ListBucket"],
                "Resource": [arn for b in PAPER_BUCKETS for arn in _bucket_arns(b)],
            },
            {
                "Sid": "ReadAndWriteRunBucket",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
                "Resource": _bucket_arns(run_bucket),
            },
            {
                "Sid": "ReadDeployKeys",
                "Effect": "Allow",
                "Action": "ssm:GetParameter",
                "Resource": [
                    f"arn:aws:ssm:{REGION}:{account_id}:parameter"
                    f"{run_secrets.PARAMETER_PREFIX}{name}"
                    for name in run_secrets.DEPLOY_KEY_PARAMETERS
                ],
            },
        ],
    }


def orchestrator_policy(
    run_bucket: str, account_id: str, topic_arn: str, worker_role_arn: str
) -> dict[str, Any]:
    """Return what the orchestrator may do beyond the worker's S3 access."""
    thread_key, thread_value = aws.THREAD_TAG
    return {
        "Version": "2012-10-17",
        "Statement": [
            *worker_policy(run_bucket, account_id)["Statement"],
            {
                "Sid": "ReadRunKeys",
                "Effect": "Allow",
                "Action": "ssm:GetParameter",
                "Resource": (
                    f"arn:aws:ssm:{REGION}:{account_id}:parameter"
                    f"{run_secrets.PARAMETER_PREFIX}*"
                ),
            },
            {
                "Sid": "ReadPublicImageParameters",
                "Effect": "Allow",
                "Action": "ssm:GetParameter",
                "Resource": f"arn:aws:ssm:{REGION}::parameter/aws/service/*",
            },
            {
                "Sid": "LaunchOnlyTaggedServers",
                "Effect": "Allow",
                "Action": "ec2:RunInstances",
                "Resource": [
                    f"arn:aws:ec2:{REGION}:{account_id}:instance/*",
                    f"arn:aws:ec2:{REGION}:{account_id}:volume/*",
                ],
                "Condition": {"StringEquals": {f"aws:RequestTag/{thread_key}": thread_value}},
            },
            {
                "Sid": "LaunchNeedsTheseToo",
                "Effect": "Allow",
                "Action": "ec2:RunInstances",
                "Resource": [
                    f"arn:aws:ec2:{REGION}::image/*",
                    f"arn:aws:ec2:{REGION}:{account_id}:subnet/*",
                    f"arn:aws:ec2:{REGION}:{account_id}:security-group/*",
                    f"arn:aws:ec2:{REGION}:{account_id}:network-interface/*",
                ],
            },
            {
                "Sid": "TagWhileLaunching",
                "Effect": "Allow",
                "Action": "ec2:CreateTags",
                "Resource": f"arn:aws:ec2:{REGION}:{account_id}:*/*",
                "Condition": {"StringEquals": {"ec2:CreateAction": "RunInstances"}},
            },
            {
                "Sid": "PassOnlyTheWorkerRole",
                "Effect": "Allow",
                "Action": "iam:PassRole",
                "Resource": worker_role_arn,
                "Condition": {"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}},
            },
            {
                "Sid": "TerminateOnlyTaggedServers",
                "Effect": "Allow",
                "Action": "ec2:TerminateInstances",
                "Resource": f"arn:aws:ec2:{REGION}:{account_id}:instance/*",
                "Condition": {"StringEquals": {f"aws:ResourceTag/{thread_key}": thread_value}},
            },
            {
                "Sid": "SeeServersAndQuotas",
                "Effect": "Allow",
                "Action": [
                    "ec2:DescribeInstances",
                    "ec2:DescribeInstanceStatus",
                    "service-quotas:GetServiceQuota",
                ],
                "Resource": "*",
            },
            {
                "Sid": "SendAlerts",
                "Effect": "Allow",
                "Action": "sns:Publish",
                "Resource": topic_arn,
            },
        ],
    }


###############################################################################
# The plan, printed before anything is created


def plan_steps(cap_usd: float, alert_email: str) -> list[str]:
    """Return, in order, what `launch --confirm` creates, so a person can review it first."""
    prefix = run_secrets.PARAMETER_PREFIX
    return [
        "Create a private, tagged S3 bucket for the run (it stays after teardown).",
        f"Create IAM role '{aws.WORKER_PROFILE}' and its instance profile. It can read the "
        f"paper buckets ({', '.join(PAPER_BUCKETS)}) and use the run bucket, nothing else.",
        f"Create IAM role '{aws.ORCHESTRATOR_PROFILE}' and its profile. It has the same S3 "
        f"access, and can read {prefix}*, launch servers that carry the worker role and the "
        "run's tags, terminate only servers with the run's tags, and publish to the alerts.",
        f"Create SNS topic '{TOPIC_NAME}' and subscribe {alert_email} (it must confirm).",
        f"Create an AWS Budget '{BUDGET_NAME}' of ${cap_usd:.0f} on the run's tag, emailing at "
        f"{' and '.join(str(p) for p in BUDGET_ALERT_PERCENTS)}% of the cap.",
        "Write the GitHub tokens, OpenAlex tokens, Semantic Scholar key and the two read-only "
        f"deploy keys to Parameter Store under {prefix} as encrypted values (names and sizes "
        "are printed, never values). The worker role can read only the two deploy keys.",
        "Record the pushed rs-graph commit in the run bucket, and upload the RS-Graph check "
        "table, the ARMM weights, the run config and each source's frame shards. Servers "
        f"clone rs-graph at that commit and sci-soft-models ({aws.SCI_SOFT_MODELS_REF}) over "
        "SSH with the deploy keys, pinning github.com's host key, and delete the keys after.",
        f"Launch the orchestrator ({ORCHESTRATOR_INSTANCE_TYPE}, "
        f"{aws.ORCHESTRATOR_DISK_GB} GB, 14-day shutdown timer) as a systemd service.",
        f"Create a CloudWatch alarm '{IDLE_ALARM_NAME}' that stops the orchestrator when its "
        "CPU idles for 6 hours.",
    ]


###############################################################################
# Creating


def create_bucket(name: str | None = None) -> str:
    """Create the private, tagged run bucket and return its name."""
    name = name or f"rsg-fullrun-{uuid.uuid4().hex[:8]}"
    s3: Any = boto3.client("s3", region_name=REGION)
    s3.create_bucket(Bucket=name)
    s3.put_public_access_block(
        Bucket=name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_tagging(Bucket=name, Tagging={"TagSet": aws.resource_tags()})
    return name


def create_role_and_profile(profile_name: str, policy: dict[str, Any]) -> str:
    """Create an IAM role with an inline policy and an instance profile of the same name."""
    iam: Any = boto3.client("iam")
    role = iam.create_role(
        RoleName=profile_name,
        AssumeRolePolicyDocument=json.dumps(trust_policy()),
        Tags=aws.resource_tags(),
    )["Role"]
    iam.put_role_policy(
        RoleName=profile_name,
        PolicyName=f"{profile_name}-policy",
        PolicyDocument=json.dumps(policy),
    )
    iam.create_instance_profile(InstanceProfileName=profile_name)
    iam.add_role_to_instance_profile(InstanceProfileName=profile_name, RoleName=profile_name)
    return role["Arn"]


def create_alert_topic(email: str) -> str:
    """Create the SNS topic, subscribe an email to it, and return the topic's ARN."""
    sns: Any = boto3.client("sns", region_name=REGION)
    topic_arn = sns.create_topic(Name=TOPIC_NAME, Tags=aws.resource_tags())["TopicArn"]
    sns.subscribe(TopicArn=topic_arn, Protocol="email", Endpoint=email)
    return topic_arn


def create_budget(account_id: str, cap_usd: float, email: str) -> None:
    """Create a budget on the run's tag that emails at 60% and 100% of the cap.

    The tag must be activated as a cost-allocation tag in the Billing console before the budget
    sees any spend.
    """
    boto3.client("budgets", region_name=REGION).create_budget(
        AccountId=account_id,
        Budget={
            "BudgetName": BUDGET_NAME,
            "BudgetLimit": {"Amount": f"{cap_usd:.2f}", "Unit": "USD"},
            "TimeUnit": "MONTHLY",
            "BudgetType": "COST",
            "CostFilters": {"TagKeyValue": [f"user:{aws.THREAD_TAG[0]}${aws.THREAD_TAG[1]}"]},
        },
        NotificationsWithSubscribers=[
            {
                "Notification": {
                    "NotificationType": "ACTUAL",
                    "ComparisonOperator": "GREATER_THAN",
                    "Threshold": float(percent),
                    "ThresholdType": "PERCENTAGE",
                },
                "Subscribers": [{"SubscriptionType": "EMAIL", "Address": email}],
            }
            for percent in BUDGET_ALERT_PERCENTS
        ],
    )


def create_idle_alarm(orchestrator_id: str, topic_arn: str) -> None:
    """Stop the orchestrator (and email) when its CPU has idled for six hours."""
    boto3.client("cloudwatch", region_name=REGION).put_metric_alarm(
        AlarmName=IDLE_ALARM_NAME,
        Namespace="AWS/EC2",
        MetricName="CPUUtilization",
        Dimensions=[{"Name": "InstanceId", "Value": orchestrator_id}],
        Statistic="Average",
        Period=300,
        EvaluationPeriods=IDLE_PERIODS,
        Threshold=IDLE_CPU_PERCENT,
        ComparisonOperator="LessThanThreshold",
        AlarmActions=[f"arn:aws:automate:{REGION}:ec2:stop", topic_arn],
    )


def launch_orchestrator(run_bucket: str) -> str:
    """Launch the orchestrator server and return its instance ID."""
    return aws.launch(
        aws.orchestrator_script(run_bucket, aws.ORCHESTRATOR_PACKAGES),
        "rsg-fullrun-orchestrator",
        ORCHESTRATOR_INSTANCE_TYPE,
        aws.ORCHESTRATOR_PROFILE,
        disk_gb=aws.ORCHESTRATOR_DISK_GB,
    )


def create_all(
    cap_usd: float,
    alert_email: str,
    secrets: dict[str, str],
    upload_inputs: Any,
    repo_root: Path,
) -> dict[str, str]:
    """Create every resource in `plan_steps` order and return their names.

    `upload_inputs(store, topic_arn)` uploads the check table, weights, config and frames;
    the code commit is recorded here, since the pushed-commit check belongs with it.
    """
    account_id = boto3.client("sts").get_caller_identity()["Account"]
    run_bucket = create_bucket()
    store = RunStore(run_bucket)
    worker_arn = create_role_and_profile(
        aws.WORKER_PROFILE, worker_policy(run_bucket, account_id)
    )
    topic_arn = create_alert_topic(alert_email)
    create_role_and_profile(
        aws.ORCHESTRATOR_PROFILE,
        orchestrator_policy(run_bucket, account_id, topic_arn, worker_arn),
    )
    create_budget(account_id, cap_usd, alert_email)
    sizes = run_secrets.push_secrets(secrets)
    print("Parameter Store:", sizes)
    commit = aws.record_commit(store, repo_root)
    upload_inputs(store, topic_arn)
    orchestrator_id = launch_orchestrator(run_bucket)
    create_idle_alarm(orchestrator_id, topic_arn)
    return {
        "run_bucket": run_bucket,
        "orchestrator_id": orchestrator_id,
        "topic_arn": topic_arn,
        "commit": commit,
    }


###############################################################################
# Removing


def teardown(run_bucket: str | None = None) -> dict[str, Any]:
    """Remove everything but the run bucket: servers, keys, alarm, budget, topic and roles."""
    removed: dict[str, Any] = {}
    terminated = {i: aws.terminate(i) for i in aws.tagged_instance_ids()}
    removed["servers"] = terminated
    removed["parameters"] = run_secrets.delete_secrets()
    account_id = boto3.client("sts").get_caller_identity()["Account"]
    boto3.client("cloudwatch", region_name=REGION).delete_alarms(AlarmNames=[IDLE_ALARM_NAME])
    steps: list[tuple[str, Any]] = [
        (
            "budget",
            lambda: boto3.client("budgets").delete_budget(
                AccountId=account_id, BudgetName=BUDGET_NAME
            ),
        ),
    ]
    sns: Any = boto3.client("sns", region_name=REGION)
    for topic in sns.list_topics()["Topics"]:
        if topic["TopicArn"].endswith(f":{TOPIC_NAME}"):
            steps.append(
                ("topic", lambda arn=topic["TopicArn"]: sns.delete_topic(TopicArn=arn))
            )
    iam: Any = boto3.client("iam")
    for profile in ROLE_NAMES:
        steps.append((f"profile {profile}", lambda p=profile: _delete_role_and_profile(iam, p)))
    for label, step in steps:
        try:
            step()
            removed[label] = "deleted"
        except ClientError as error:
            removed[label] = f"not deleted: {error.response['Error']['Code']}"
    return removed


def _delete_role_and_profile(iam: Any, name: str) -> None:
    iam.remove_role_from_instance_profile(InstanceProfileName=name, RoleName=name)
    iam.delete_instance_profile(InstanceProfileName=name)
    iam.delete_role_policy(RoleName=name, PolicyName=f"{name}-policy")
    iam.delete_role(RoleName=name)

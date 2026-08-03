from functools import lru_cache

import boto3
from botocore.exceptions import ClientError


@lru_cache
def get_s3_client():
    return boto3.client("s3")


def upload_to_s3(bucket: str, key: str, content: bytes) -> None:
    get_s3_client().put_object(Bucket=bucket, Key=key, Body=content)


def download_from_s3(bucket: str, key: str) -> bytes:
    try:
        response = get_s3_client().get_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            raise FileNotFoundError(f"S3 object not found: s3://{bucket}/{key}") from e
        raise
    return response["Body"].read()

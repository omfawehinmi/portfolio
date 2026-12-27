# IAM for local kg-api SSM reads

Courtland applies this after Michael's go. This slice does not create users, profiles, parameters, or policies.

## Local identity

- AWS profile name: `kg-explorer` (`KG_AWS_PROFILE`, configurable)
- IAM user: `kg-explorer-local`
- Region: `us-east-2`
- Account: `727646487722`
- `kg-api` must not use the `default` profile, `super_user`, or the environment credential chain

If the `kg-explorer` profile is missing or a read fails, Grok and OpenAI stay **not configured**. Local Qwen still works.

## Parameters

Read by exact name only:

- `/myorglab/llm/xai_api_key`
- `/myorglab/llm/openai_api_key`

The server calls `ssm get-parameter --name <exact-name> --with-decryption`. It does not call `DescribeParameters` or `GetParametersByPath`. `ParameterNotFound` and `AccessDenied` both map to **not configured**. Results are cached for about 5 minutes. Values are never logged.

## Minimum policy

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "KgExplorerReadLlmParameters",
      "Effect": "Allow",
      "Action": ["ssm:GetParameter"],
      "Resource": "arn:aws:ssm:us-east-2:727646487722:parameter/myorglab/llm/*"
    }
  ]
}
```

`ssm:GetParameter` with decryption is enough for SecureString reads when SSM uses the AWS-managed `aws/ssm` key. If the parameters use a customer managed KMS key, add `kms:Decrypt` on that key ARN.

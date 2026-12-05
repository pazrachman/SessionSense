#!/bin/sh
# Writes the S3 gateway identity config from S3_ACCESS_KEY / S3_SECRET_KEY,
# then starts SeaweedFS. With an identity configured, unsigned requests are refused.
# The keys are never printed.
set -eu

: "${S3_ACCESS_KEY:?S3_ACCESS_KEY must be set}"
: "${S3_SECRET_KEY:?S3_SECRET_KEY must be set}"

# Only characters that are safe inside the JSON string below.
case "${S3_ACCESS_KEY}${S3_SECRET_KEY}" in
  *[!A-Za-z0-9._~+/=-]*)
    echo "S3_ACCESS_KEY and S3_SECRET_KEY may only contain letters, digits and ._~+/=-" >&2
    exit 1
    ;;
esac

config_dir=/tmp/seaweedfs
config="${config_dir}/s3.json"
mkdir -p "${config_dir}"
umask 077
cat > "${config}" <<JSON
{
  "identities": [
    {
      "name": "sessionsense",
      "credentials": [{"accessKey": "${S3_ACCESS_KEY}", "secretKey": "${S3_SECRET_KEY}"}],
      "actions": ["Admin", "Read", "Write", "List", "Tagging"]
    }
  ]
}
JSON

exec weed server -dir=/data -ip.bind=0.0.0.0 -s3 -s3.port=8333 -s3.config="${config}"

#!/usr/bin/env bash
# Build, push and deploy the pipeline control API as a Cloud Run Service.
#
# The image is built on Cloud Build (no local Docker needed) and the service runs as
# the challenge service account. Deploy the jobs first (./infra/deploy_jobs.sh).
#
# Usage:
#   ./infra/deploy_api.sh
#   PROJECT_ID=my-project REGION=us-east1 MIN_INSTANCES=1 ./infra/deploy_api.sh
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: define PROJECT_ID (export PROJECT_ID=...) or run 'gcloud config set project ...'" >&2
  exit 1
fi
REGION="${REGION:-us-central1}"

# Must match infra/bootstrap.sh and infra/deploy_jobs.sh
SA_EMAIL="${SA_NAME:-mle-challenge-sa}@${PROJECT_ID}.iam.gserviceaccount.com"
AR_REPOSITORY="${AR_REPOSITORY:-mle-challenge}"
BUCKET_ARTIFACTS="${GCP_BUCKET_ARTIFACTS:-${PROJECT_ID}-mle-artifacts}"
BUCKET_INPUT="${GCP_BUCKET_INPUT:-${PROJECT_ID}-mle-input}"
BQ_DATASET="${BQ_DATASET:-mle_challenge}"
BQ_RAW_TABLE="${BQ_RAW_TABLE:-raw_flights}"
BQ_PREDICTIONS_TABLE="${BQ_PREDICTIONS_TABLE:-predictions}"

SERVICE_NAME="${SERVICE_NAME:-mle-api}"
# 0 = scale to zero (cheaper, first request is slower); 1 = always warm.
MIN_INSTANCES="${MIN_INSTANCES:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${TAG:-$(date +%Y%m%d%H%M%S)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPOSITORY}/mle-api"

log() { printf '\n==> %s\n' "$*"; }

log "Building and pushing ${IMAGE}:${TAG} on Cloud Build"
gcloud builds submit "${ROOT_DIR}" \
  --project="${PROJECT_ID}" \
  --config="${ROOT_DIR}/infra/cloudbuild.yaml" \
  --service-account="projects/${PROJECT_ID}/serviceAccounts/${SA_EMAIL}" \
  --substitutions="_DOCKERFILE=Dockerfile.api,_IMAGE=${IMAGE},_TAG=${TAG}"

# The train/predict endpoints wait for a Cloud Run Job, so the request timeout
# must exceed the job duration (the API waits at most 840s).
log "Deploying Cloud Run Service ${SERVICE_NAME}"
gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE}:${TAG}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --service-account="${SA_EMAIL}" \
  --allow-unauthenticated \
  --memory=1Gi \
  --cpu=1 \
  --concurrency=80 \
  --timeout=900 \
  --min-instances="${MIN_INSTANCES}" \
  --max-instances=5 \
  --port=8080 \
  --set-env-vars="DEPLOYMENT_MODE=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},GCP_BUCKET_ARTIFACTS=${BUCKET_ARTIFACTS},GCP_BUCKET_INPUT=${BUCKET_INPUT},BQ_DATASET=${BQ_DATASET},BQ_RAW_TABLE=${BQ_RAW_TABLE},BQ_PREDICTIONS_TABLE=${BQ_PREDICTIONS_TABLE}"

URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)')"
log "API deployed: ${URL}"
echo "Try: curl ${URL}/health"

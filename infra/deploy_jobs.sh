#!/usr/bin/env bash
# Build, push and deploy a pipeline as a Cloud Run Job.
#
# The image is built on Cloud Build (no local Docker needed), running as the
# challenge service account.
#
# Prerequisites: ./infra/bootstrap.sh already ran and `gcloud auth login` is done.
#
# Usage:
#   ./infra/deploy_jobs.sh training|serving            # build + push + deploy
#   ./infra/deploy_jobs.sh training|serving --execute  # ... and run it, waiting for the result
#   PROJECT_ID=my-project REGION=us-east1 ./infra/deploy_jobs.sh training
set -euo pipefail

PIPELINE="${1:-}"
EXECUTE="${2:-}"
if [[ "${PIPELINE}" != "training" && "${PIPELINE}" != "serving" ]]; then
  echo "Usage: $0 training|serving [--execute]" >&2
  exit 1
fi

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: define PROJECT_ID (export PROJECT_ID=...) or run 'gcloud config set project ...'" >&2
  exit 1
fi
REGION="${REGION:-us-central1}"

# Must match infra/bootstrap.sh
SA_EMAIL="${SA_NAME:-mle-challenge-sa}@${PROJECT_ID}.iam.gserviceaccount.com"
AR_REPOSITORY="${AR_REPOSITORY:-mle-challenge}"
BUCKET_ARTIFACTS="${GCP_BUCKET_ARTIFACTS:-${PROJECT_ID}-mle-artifacts}"
BUCKET_INPUT="${GCP_BUCKET_INPUT:-${PROJECT_ID}-mle-input}"
BQ_DATASET="${BQ_DATASET:-mle_challenge}"
BQ_RAW_TABLE="${BQ_RAW_TABLE:-raw_flights}"
BQ_PREDICTIONS_TABLE="${BQ_PREDICTIONS_TABLE:-predictions}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${TAG:-$(date +%Y%m%d%H%M%S)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPOSITORY}/mle-${PIPELINE}"
JOB_NAME="mle-${PIPELINE}"

log() { printf '\n==> %s\n' "$*"; }

log "Building and pushing ${IMAGE}:${TAG} on Cloud Build"
gcloud builds submit "${ROOT_DIR}" \
  --project="${PROJECT_ID}" \
  --config="${ROOT_DIR}/infra/cloudbuild.yaml" \
  --service-account="projects/${PROJECT_ID}/serviceAccounts/${SA_EMAIL}" \
  --substitutions="_DOCKERFILE=Dockerfile.${PIPELINE},_IMAGE=${IMAGE},_TAG=${TAG}"

log "Deploying Cloud Run Job ${JOB_NAME}"
gcloud run jobs deploy "${JOB_NAME}" \
  --image="${IMAGE}:${TAG}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --service-account="${SA_EMAIL}" \
  --memory=2Gi \
  --cpu=1 \
  --max-retries=0 \
  --task-timeout=900s \
  --set-env-vars="DEPLOYMENT_MODE=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},GCP_BUCKET_ARTIFACTS=${BUCKET_ARTIFACTS},GCP_BUCKET_INPUT=${BUCKET_INPUT},BQ_DATASET=${BQ_DATASET},BQ_RAW_TABLE=${BQ_RAW_TABLE},BQ_PREDICTIONS_TABLE=${BQ_PREDICTIONS_TABLE}"

if [[ "${EXECUTE}" == "--execute" ]]; then
  log "Executing ${JOB_NAME} (waiting for completion)"
  gcloud run jobs execute "${JOB_NAME}" \
    --region="${REGION}" --project="${PROJECT_ID}" --wait
fi

log "Done: ${JOB_NAME}"

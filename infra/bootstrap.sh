#!/usr/bin/env bash
# Bootstrap de la infraestructura GCP del reto (Parte II y base de la Parte VI).
#
# Es idempotente: se puede ejecutar varias veces sin romper nada.
# Prerrequisitos (manuales, una sola vez):
#   - Proyecto GCP creado y con facturación vinculada.
#   - `gcloud auth login` hecho con una cuenta con permisos de Owner/Editor.
#
# Uso:
#   ./infra/bootstrap.sh
#   PROJECT_ID=otro-proyecto REGION=us-east1 ./infra/bootstrap.sh
set -euo pipefail

# ---------------------------------------------------------------------------
# Configuración (sobrescribible con variables de entorno)
# ---------------------------------------------------------------------------
# PROJECT_ID no se guarda en el repo: se toma de la variable de entorno o, si no
# existe, del proyecto activo de gcloud (`gcloud config get-value project`).
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: define PROJECT_ID (export PROJECT_ID=...) o ejecuta 'gcloud config set project ...'" >&2
  exit 1
fi
REGION="${REGION:-us-central1}"

SA_NAME="${SA_NAME:-mle-challenge-sa}"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

# Estos nombres deben coincidir con las variables de entorno de challenge/config.py
BUCKET_INPUT="${GCP_BUCKET_INPUT:-${PROJECT_ID}-mle-input}"
BUCKET_ARTIFACTS="${GCP_BUCKET_ARTIFACTS:-${PROJECT_ID}-mle-artifacts}"
BQ_DATASET="${BQ_DATASET:-mle_challenge}"
BQ_RAW_TABLE="${BQ_RAW_TABLE:-raw_flights}"
BQ_SERVING_TABLE="${BQ_SERVING_TABLE:-serving_input}"
# La tabla de predicciones la crea el serving pipeline (WRITE_TRUNCATE); no se crea aquí.
AR_REPOSITORY="${AR_REPOSITORY:-mle-challenge}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

log() { printf '\n==> %s\n' "$*"; }

gcloud config set project "${PROJECT_ID}" >/dev/null

# ---------------------------------------------------------------------------
# 1. APIs
# ---------------------------------------------------------------------------
log "Habilitando APIs"
gcloud services enable \
  run.googleapis.com \
  bigquery.googleapis.com \
  storage.googleapis.com \
  artifactregistry.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  cloudresourcemanager.googleapis.com \
  cloudbuild.googleapis.com \
  --project="${PROJECT_ID}"

# ---------------------------------------------------------------------------
# 2. Service account única + roles
# ---------------------------------------------------------------------------
log "Service account ${SA_EMAIL}"
if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="MLE Challenge SA" \
    --project="${PROJECT_ID}"
fi

for ROLE in \
  run.admin \
  bigquery.dataEditor \
  bigquery.jobUser \
  storage.objectAdmin \
  artifactregistry.writer \
  cloudbuild.builds.builder \
  logging.logWriter \
  serviceusage.serviceUsageConsumer \
  iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/${ROLE}" \
    --condition=None >/dev/null
done

# ---------------------------------------------------------------------------
# 3. Buckets de Cloud Storage
# ---------------------------------------------------------------------------
create_bucket() {
  local bucket="$1"
  if ! gcloud storage buckets describe "gs://${bucket}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud storage buckets create "gs://${bucket}" \
      --project="${PROJECT_ID}" \
      --location="${REGION}" \
      --uniform-bucket-level-access
  fi
}

log "Buckets"
create_bucket "${BUCKET_INPUT}"
create_bucket "${BUCKET_ARTIFACTS}"

log "Subiendo CSVs al bucket de entrada"
gcloud storage cp "${ROOT_DIR}/data/data.csv"           "gs://${BUCKET_INPUT}/data.csv"
gcloud storage cp "${ROOT_DIR}/data/serving_input.csv"  "gs://${BUCKET_INPUT}/serving_input.csv"

# ---------------------------------------------------------------------------
# 4. BigQuery: dataset y tablas
# ---------------------------------------------------------------------------
log "Dataset de BigQuery"
if ! bq --project_id="${PROJECT_ID}" show --dataset "${PROJECT_ID}:${BQ_DATASET}" >/dev/null 2>&1; then
  bq --project_id="${PROJECT_ID}" --location="${REGION}" mk --dataset "${PROJECT_ID}:${BQ_DATASET}"
fi

# --replace hace la carga idempotente (sobrescribe la tabla).
# Esquema explícito: --autodetect falla porque Vlo-I / Vlo-O son números de vuelo
# mezclados ("166.0", letras, etc.). Se conservan los nombres originales de columna
# (Fecha-I, AÑO, ...), que el modelo espera tal cual vienen en el CSV.
RAW_SCHEMA='Fecha-I:DATETIME,Vlo-I:STRING,Ori-I:STRING,Des-I:STRING,Emp-I:STRING,Fecha-O:DATETIME,Vlo-O:STRING,Ori-O:STRING,Des-O:STRING,Emp-O:STRING,DIA:INTEGER,MES:INTEGER,AÑO:INTEGER,DIANOM:STRING,TIPOVUELO:STRING,OPERA:STRING,SIGLAORI:STRING,SIGLADES:STRING'
SERVING_SCHEMA='OPERA:STRING,TIPOVUELO:STRING,MES:INTEGER'

load_table() {
  local table="$1" blob="$2" schema="$3"
  bq --project_id="${PROJECT_ID}" --location="${REGION}" load \
    --source_format=CSV \
    --skip_leading_rows=1 \
    --replace \
    "${BQ_DATASET}.${table}" \
    "gs://${BUCKET_INPUT}/${blob}" \
    "${schema}"
}

log "Cargando tablas"
load_table "${BQ_RAW_TABLE}"     "data.csv"          "${RAW_SCHEMA}"
load_table "${BQ_SERVING_TABLE}" "serving_input.csv" "${SERVING_SCHEMA}"

# ---------------------------------------------------------------------------
# 5. Artifact Registry (imágenes Docker de api, training y serving)
# ---------------------------------------------------------------------------
log "Artifact Registry"
if ! gcloud artifacts repositories describe "${AR_REPOSITORY}" \
  --location="${REGION}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPOSITORY}" \
    --repository-format=docker \
    --location="${REGION}" \
    --project="${PROJECT_ID}" \
    --description="Imagenes del MLE challenge"
fi

# ---------------------------------------------------------------------------
# 6. Workload Identity Federation: lets GitHub Actions deploy without JSON keys
# ---------------------------------------------------------------------------
# Repository allowed to impersonate the service account ("owner/name"). Defaults to
# the `origin` remote; set GITHUB_REPOSITORY to override.
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-$(git -C "${ROOT_DIR}" remote get-url origin 2>/dev/null \
  | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##' || true)}"
WIF_POOL="${WIF_POOL:-github-pool}"
WIF_PROVIDER="${WIF_PROVIDER:-github-provider}"
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
WIF_PROVIDER_NAME=""

if [[ -z "${GITHUB_REPOSITORY}" ]]; then
  log "Skipping Workload Identity Federation (set GITHUB_REPOSITORY=owner/repo to enable it)"
else
  log "Workload Identity Federation for ${GITHUB_REPOSITORY}"
  if ! gcloud iam workload-identity-pools describe "${WIF_POOL}" \
    --location=global --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud iam workload-identity-pools create "${WIF_POOL}" \
      --location=global --project="${PROJECT_ID}" \
      --display-name="GitHub Actions"
  fi

  # The attribute condition restricts the provider to this single repository.
  if ! gcloud iam workload-identity-pools providers describe "${WIF_PROVIDER}" \
    --workload-identity-pool="${WIF_POOL}" \
    --location=global --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud iam workload-identity-pools providers create-oidc "${WIF_PROVIDER}" \
      --workload-identity-pool="${WIF_POOL}" \
      --location=global --project="${PROJECT_ID}" \
      --issuer-uri="https://token.actions.githubusercontent.com" \
      --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
      --attribute-condition="assertion.repository=='${GITHUB_REPOSITORY}'"
  fi

  gcloud iam service-accounts add-iam-policy-binding "${SA_EMAIL}" \
    --project="${PROJECT_ID}" \
    --role="roles/iam.workloadIdentityUser" \
    --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${WIF_POOL}/attribute.repository/${GITHUB_REPOSITORY}" \
    >/dev/null

  WIF_PROVIDER_NAME="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${WIF_POOL}/providers/${WIF_PROVIDER}"
fi

# ---------------------------------------------------------------------------
# Resumen: valores para el .env / --set-env-vars de Cloud Run
# ---------------------------------------------------------------------------
log "Listo. Variables de entorno para la aplicacion:"
cat <<EOF
DEPLOYMENT_MODE=gcp
GCP_PROJECT_ID=${PROJECT_ID}
GCP_REGION=${REGION}
GCP_BUCKET_INPUT=${BUCKET_INPUT}
GCP_BUCKET_ARTIFACTS=${BUCKET_ARTIFACTS}
BQ_DATASET=${BQ_DATASET}
BQ_RAW_TABLE=${BQ_RAW_TABLE}
BQ_PREDICTIONS_TABLE=predictions
EOF

if [[ -n "${WIF_PROVIDER_NAME}" ]]; then
  log "GitHub repository variables for the CD workflow (Settings > Secrets and variables > Actions > Variables):"
  cat <<EOF
GCP_PROJECT_ID=${PROJECT_ID}
GCP_REGION=${REGION}
GCP_SERVICE_ACCOUNT=${SA_EMAIL}
GCP_WORKLOAD_IDENTITY_PROVIDER=${WIF_PROVIDER_NAME}
EOF
fi

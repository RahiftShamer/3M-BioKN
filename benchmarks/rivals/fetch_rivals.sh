#!/usr/bin/env bash
# Download official upstream releases of the rival biomedical knowledge graphs
# (Hetionet v1.0, PrimeKG, OptimusKG) and HGNC symbol table for local comparison.
#
# 3M-BioKN does NOT redistribute third-party knowledge graph data. Run this script
# to fetch files directly from their authoritative upstream repositories.
#
# Usage:
#   bash benchmarks/rivals/fetch_rivals.sh [OUTPUT_DIR]
#   RIVALS_DATA_DIR=/path/to/rivals bash benchmarks/rivals/fetch_rivals.sh
set -euo pipefail

OUT_DIR="${1:-${RIVALS_DATA_DIR:-./data/rivals}}"
mkdir -p "${OUT_DIR}"

fetch() {
  local url="$1"
  local subdir="$2"
  local filename="$3"
  local expected_md5="${4:-}"
  mkdir -p "${OUT_DIR}/${subdir}"
  local target="${OUT_DIR}/${subdir}/${filename}"
  if [[ ! -f "${target}" ]]; then
    echo "[fetch] ${subdir}/${filename}"
    curl -fsSL --retry 3 -o "${target}" "${url}"
  else
    echo "[skip]  ${subdir}/${filename} (already exists)"
  fi
  if [[ -n "${expected_md5}" ]]; then
    echo "${expected_md5}  ${target}" | md5sum -c -
  fi
}

# 1. HGNC complete gene symbol mapping table
fetch "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt" \
      "hgnc" "hgnc_complete_set.txt"

# 2. Hetionet v1.0 (CC0 1.0, Himmelstein et al. 2017 eLife)
fetch "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-nodes.tsv" \
      "hetionet" "hetionet-v1.0-nodes.tsv"
fetch "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz" \
      "hetionet" "hetionet-v1.0-edges.sif.gz"

# 3. PrimeKG (CC0 1.0, Chandak et al. 2023 Scientific Data, doi:10.7910/DVN/IXA7BM)
fetch "https://dataverse.harvard.edu/api/access/datafile/6180617" \
      "primekg" "nodes.csv"
fetch "https://dataverse.harvard.edu/api/access/datafile/6180616" \
      "primekg" "edges.csv" "5d4d211a22e88544b78fde2735e797bc"

# 4. OptimusKG (Vittor et al. 2026, Harvard Dataverse doi:10.7910/DVN/IYNGEV)
while read -r fid fname md5; do
  fetch "https://dataverse.harvard.edu/api/access/datafile/${fid}" \
        "optimuskg/nodes" "nodes_${fname}" "${md5}"
done << 'NODES_EOF'
14220913 anatomy.parquet 0a170a3cf3330729050356c811c29732
14220903 biological_process.parquet 49316880487e2858405b7b74c1f2a70b
14220899 cellular_component.parquet 66fef10252a804c148b02e81060eb4c2
14220892 disease.parquet f7f3c7b26276367204ff11ebcffdd2b9
14220910 drug.parquet d1c0a5addd593eab20dd81fa754e8e01
14220912 exposure.parquet 367d9405e1f487005f863d687b8cff04
14220882 gene.parquet edf81a21db68658381c063e21d1080d2
14220891 molecular_function.parquet bf5db8373c6e186ddc3eb852de95ec68
14220888 pathway.parquet 7f2b6f03145447405a236eb566a402fa
14220905 phenotype.parquet 5fdf59c0023ef2b4670a1c7d5aa1880b
NODES_EOF

while read -r fid fname md5; do
  fetch "https://dataverse.harvard.edu/api/access/datafile/${fid}" \
        "optimuskg/edges" "${fname}" "${md5}"
done << 'EDGES_EOF'
14220907 gene_gene.parquet 2e281e797acc656b2cf167830b50763c
14220896 pathway_gene.parquet 07f1de24fa0f5e9bbdfe76c8b65abfcd
14220920 exposure_gene.parquet 861af05237860a623487a70af44abd2a
14220895 drug_gene.parquet 23765ec8802fccaec1e107f9fe135d59
14220894 molecular_function_gene.parquet c0b94c4be672ca62cd10fbbcf9b3273c
14220917 cellular_component_gene.parquet 9a25fa70a833705ddbba4887237d7cef
14220919 biological_process_gene.parquet 680ecd25bac294010c11eb119d33678b
14220885 phenotype_gene.parquet d5287108e5ef8bdea4c17f67058ce70d
14220890 anatomy_gene.parquet 4879da1cd0d70bd901f10b01a5a3a884
14220918 disease_gene.parquet 4e896612f11625d2666f00ca29101a97
EDGES_EOF

echo "All rival KG upstream files fetched into ${OUT_DIR}."

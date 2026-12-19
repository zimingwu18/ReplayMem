set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
work="$project/.build/alfworld"
cache="$HOME/.cache/replaymem-alfworld"
export PYTHONPATH="$cache/env:$cache/python:$cache/torch"
export ALFWORLD_DATA="$cache/data"
export ALF_GAME_MANIFEST="$work/games.json"
export EMB_VLLM_SERVER=127.0.0.1 EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
export EMBEDDING_BATCH_SIZE=8 EMBEDDING_MAX_CHARS=10000
export OPENAI_BASE_IP_ADDR=127.0.0.1:8001 OPENAI_API_KEY=replaymem-local
export MODEL_NAME=Qwen/Qwen3-4B-Instruct-2507 MEMORY_MODEL_NAME=Qwen/Qwen3-4B-Instruct-2507
export ENV_NAME=alfworld MODEL_CONTEXT_WINDOW_TOKENS=8192
export TEMPERATURE=0.7 ACTION_MAX_TOKENS=256 STRATEGY_MAX_TOKENS=256 RETRIEVAL_OUTPUT_TOKEN_RESERVE=256
export ALF_HISTORY_STEPS=16 RETRIEVAL_TOPK=1
export ENV_BATCH_SIZE=3 CONCURRENT_ENV_BATCH_SIZE=1 MAX_STEPS=50
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export TRAIN_ROLLOUTS=1 TEST_TIMES=1 RAY_DEDUP_LOGS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
stage=${1:?Use smoke, train, index, eval, or full}
if [[ "$stage" == full ]]; then
  shift
  cd "$project"
  exec python3 -m replaymem.alfworld.full "$@"
fi
cd "$work/adamem-final"
case "$stage" in
 smoke)
  python3 -c 'import alfworld, textworld, torch, hnswlib; print(textworld.__version__, torch.__version__)'
  SPLIT=train MEM_TYPE= EVAL_BATCH_SIZE=1 ENV_BATCH_SIZE=1 MAX_STEPS=2 RUN_TAG=smoke python3 -u -m examples.prompt_agent.gpt4o_alfworld
  ;;
 train)
  SPLIT=train MEM_TYPE= EVAL_BATCH_SIZE=18 RUN_TAG=train18 python3 -u -m examples.prompt_agent.gpt4o_alfworld
  ;;
 index)
  export ALF_TRAIN_TRAJECTORIES=${2:?Pass training trajectory file}
  python3 -u build_index.py --dataset_name alfworld --base_model_name "$MODEL_NAME" --correct_only
  python3 -u build_index_traj_level.py --dataset_name alfworld --base_model_name "$MODEL_NAME" --correct_only
  ;;
 eval)
  mode=${2-}
  SPLIT=eval_out_of_distribution EVAL_BATCH_SIZE=12 MEM_TYPE="$mode" CORRECT_ONLY=true RUN_TAG=eval12 python3 -u -m examples.prompt_agent.gpt4o_alfworld
  ;;
 *) echo "Unknown stage $stage" >&2; exit 2;;
esac
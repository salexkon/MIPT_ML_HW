#!/usr/bin/env bash
# Использование:
#   bash run_all.sh                           # все configs/*.yaml
#   bash run_all.sh configs/m01.yaml ...      # только указанные
set -u

DATA=data
mkdir -p logs

if [ $# -gt 0 ]; then
    CONFIGS=("$@")
else
    CONFIGS=(configs/*.yaml)
fi

for cfg in "${CONFIGS[@]}"; do
    name=$(sed -n 's/^name:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$cfg" | head -n 1)
    if [ -z "$name" ]; then
        echo "!!! в $cfg нет поля name, пропускаю"
        continue
    fi

    if [ -f "runs/$name/metrics.json" ]; then
        echo "--- $name: уже есть runs/$name, пропускаю ---"
        continue
    fi

    echo "=== $name: $(date +%H:%M:%S) ==="
    python -m src.train --config "$cfg" --data "$DATA" 2>&1 | tee "logs/$name.log"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then
        echo "!!! $name завершился с ошибкой, смотрите logs/$name.log"
    fi
done

echo "Готово: $(date +%H:%M:%S)"
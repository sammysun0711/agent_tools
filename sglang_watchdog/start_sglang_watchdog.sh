nohup python3 sglang_watchdog.py \
        --log logs/sglang_watchdog.log \
        --jsonl logs/sglang_watchdog.jsonl \
        >> logs/sglang_watchdog_daemon.log 2>&1 &
echo $! > logs/sglang_watchdog.pid


#!/bin/bash
while true; do /root/reap.sh /root/evals/*/log.txt /root/evals-done/*/log.txt 2>/dev/null | grep -v "reaped 0$"; /root/stallkill.sh /root/evals/*/; sleep 120; done

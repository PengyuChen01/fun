#!/bin/bash
cd "/home/chen/fun"
PROMPT=$(cat ".autonomous/worker-prompt.md")
exec claude --dangerously-skip-permissions "$PROMPT"

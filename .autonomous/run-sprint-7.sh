#!/bin/bash
cd "/home/chen/fun"
PROMPT=$(cat ".autonomous/sprint-prompt.md")
exec claude --dangerously-skip-permissions "$PROMPT"

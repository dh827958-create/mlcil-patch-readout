#!/bin/bash
# usage: wait_kernel.sh <user/slug>  -- polls until the kernel leaves RUNNING/QUEUED
export KAGGLE_API_TOKEN=${KAGGLE_TOKEN_1:?set KAGGLE_TOKEN_1}
while true; do s=$(kaggle kernels status "$1" 2>&1); case "$s" in *RUNNING*|*QUEUED*) sleep 60;; *) echo "$s"; break;; esac; done

#!/bin/bash
cd /ossfs/workspace/verl
export PYTHONPATH=/ossfs/workspace/verl:$PYTHONPATH

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
 --config train_medical_intent.yaml \
 2>&1 | tee verl_medical_intent.log 
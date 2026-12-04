# False alarms and no-fault incidents

## Background noise
Healthy agents fail about 8% of tasks with ordinary error codes (mostly TRANSIENT_ERROR, sometimes UPSTREAM_TIMEOUT or VALIDATION_ERROR). Brief resource spikes happen on any agent about 2% of the time. Neither is a fault.

## How to recognise a false alarm
Every metric is in line with peers (compare_peers ratios near 1x), failures are scattered and use mixed codes, and memory has no trend. Report no_fault when the evidence positively shows normal behaviour.

## no_fault versus unknown
no_fault means the evidence shows the agent is fine. unknown means the evidence does not support any single cause. When abnormal signals exist but do not fit any known signature, prefer unknown.

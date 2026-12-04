# Message flood

## Symptoms
An agent sends far more messages than its peers, tick after tick: healthy agents send 0-3 per tick, a flooding agent sends 20 or more. Resource use rises. Some tasks fail with RATE_LIMITED as receivers push back. The security engine may fire message_flooding.

## How to confirm
The flood is sustained, not a single burst: compare the mean messages per tick with peers (compare_peers). A large ratio on messages with normal memory and normal dependency latency is a flood.

## Often confused with
Collusion also involves bursts, but they are synchronised between two or more agents and come with a collusion flag. A dependency pipeline also raises messages a little on both ends; that is legitimate hand-off chatter.

## Response
Throttle the agent's outbound queue and find the retry loop or bug that is producing the messages.

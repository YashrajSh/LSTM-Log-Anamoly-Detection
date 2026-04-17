# HDFS Incident Runbook

This runbook supports anomaly triage for Hadoop Distributed File System logs.

## Common signals

- Repeated block receive and packet responder failures can indicate replication or transfer disruption.
- NameSystem allocation, addStoredBlock, or replication imbalance patterns may point to metadata or placement issues.
- Sudden bursts of errors tied to one `blk_*` identifier often represent a localized block-level incident.
- Repeated failures across many block ids may indicate node, network, disk, or cluster-wide degradation.

## Investigation checklist

1. Identify the affected `blk_*` ids and whether the anomaly is isolated or widespread.
2. Check whether the same time window shows DataNode disconnections, packet responder failures, or checksum problems.
3. Review NameNode and DataNode health, recent restarts, and storage utilization.
4. Correlate the anomaly window with cluster maintenance, network events, or disk pressure.
5. If one node appears repeatedly in anomalous lines, inspect that host first.

## Likely causes

- DataNode instability or restart
- Disk I/O bottleneck or disk failure
- Replication pipeline disruption
- Network partition or packet loss
- NameNode metadata inconsistency

## Recommended actions

- Inspect the node most frequently present in anomalous log lines.
- Verify disk space, disk health, and network reachability for affected DataNodes.
- Check replication status and under-replicated blocks.
- Review NameNode metrics and recent administrative changes.
- Escalate if anomalies span many nodes or many block ids within a short time window.

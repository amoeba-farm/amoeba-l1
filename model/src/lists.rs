//! Both lists, by position, and how each reads the other (specification §2
//! and §5).
//!
//! Position 0 of each list is its genesis; each accepted node adds one. A
//! node names a position of the other list and every event in it reads that
//! list's state there. A model may keep every position whole, so it does.
//!
//! A node is refused, changing nothing and adding no position, when it is
//! empty, names a position the other list does not have, names an earlier
//! position of the other list than one this list already named, or (an
//! oracle node) carries a time earlier than the previous oracle node's. In an
//! accepted node a rejected event changes nothing and the others still apply.
use crate::oracle::{Call, Ctx, OracleList};
use crate::stake::{Event, StakeList};
use crate::{Error, Id, Res};

#[derive(Clone, Debug)]
pub struct Lists {
    stake: Vec<StakeList>,
    oracle: Vec<OracleList>,
    /// The time each oracle position carries (genesis: its time).
    oracle_times: Vec<u64>,
    /// The latest oracle position the staking list named, and the latest
    /// staking position the oracle list named.
    stake_reads: usize,
    oracle_reads: usize,
}

impl Lists {
    /// Both lists at genesis; the oracle list's genesis carries `time`.
    pub fn genesis(stake: StakeList, oracle: OracleList, time: u64) -> Self {
        Self {
            stake: vec![stake],
            oracle: vec![oracle],
            oracle_times: vec![time],
            stake_reads: 0,
            oracle_reads: 0,
        }
    }

    /// One node of the staking list: `events`, each with its signer, reading
    /// the oracle list at `oracle_pos`. Each event's own result, or the
    /// node's refusal.
    pub fn stake_node(&mut self, events: &[(Id, Event)], oracle_pos: usize) -> Res<Vec<Res<()>>> {
        if events.is_empty() {
            return Err(Error("an empty node"));
        }
        let oracle = self
            .oracle
            .get(oracle_pos)
            .ok_or(Error("no such oracle position"))?;
        if oracle_pos < self.stake_reads {
            return Err(Error("an earlier oracle position than one already named"));
        }
        let mut next = self.stake_now().clone();
        next.at_position(self.stake.len() as u64);
        let results = events
            .iter()
            .map(|(signer, event)| next.apply(signer, event, oracle))
            .collect();
        self.stake.push(next);
        self.stake_reads = oracle_pos;
        Ok(results)
    }

    /// One node of the oracle list at `time`: what fell due runs first
    /// ([`OracleList::tick`]), then `calls`, each with its signers (the
    /// sender first), reading the staking list at `stake_pos`. Each call's
    /// own result, or the node's refusal.
    pub fn oracle_node(
        &mut self,
        time: u64,
        calls: &[(Vec<Id>, Call)],
        stake_pos: usize,
    ) -> Res<Vec<Res<()>>> {
        if calls.is_empty() {
            return Err(Error("an empty node"));
        }
        let stake = self
            .stake
            .get(stake_pos)
            .ok_or(Error("no such staking position"))?;
        if stake_pos < self.oracle_reads {
            return Err(Error("an earlier staking position than one already named"));
        }
        if time < self.oracle_time() {
            return Err(Error("a node earlier than its parent"));
        }
        let position = self.oracle.len() as u64;
        let mut next = self.oracle_now().clone();
        next.tick(time, position)?;
        let results = calls
            .iter()
            .map(|(signers, call)| {
                let Some(&signer) = signers.first() else {
                    return Err(Error("unsigned"));
                };
                let ctx = Ctx {
                    now: time,
                    height: position,
                    signer,
                    signers: signers.clone(),
                };
                next.apply(&ctx, call, stake)
            })
            .collect();
        self.oracle.push(next);
        self.oracle_times.push(time);
        self.oracle_reads = stake_pos;
        Ok(results)
    }

    /// The staking list at its latest position.
    pub fn stake_now(&self) -> &StakeList {
        self.stake.last().expect("genesis is position 0")
    }

    /// The oracle list at its latest position.
    pub fn oracle_now(&self) -> &OracleList {
        self.oracle.last().expect("genesis is position 0")
    }

    /// The staking list at `position`.
    pub fn stake_at(&self, position: usize) -> Option<&StakeList> {
        self.stake.get(position)
    }

    /// The oracle list at `position`.
    pub fn oracle_at(&self, position: usize) -> Option<&OracleList> {
        self.oracle.get(position)
    }

    /// The latest position of the staking list.
    pub fn stake_pos(&self) -> usize {
        self.stake.len() - 1
    }

    /// The latest position of the oracle list.
    pub fn oracle_pos(&self) -> usize {
        self.oracle.len() - 1
    }

    /// The time oracle position `position` carries.
    pub fn oracle_time_at(&self, position: usize) -> Option<u64> {
        self.oracle_times.get(position).copied()
    }

    /// The time the oracle list's latest position carries.
    pub fn oracle_time(&self) -> u64 {
        *self.oracle_times.last().expect("genesis is position 0")
    }
}

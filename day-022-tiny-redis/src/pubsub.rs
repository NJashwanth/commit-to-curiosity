//! Publish/subscribe: the channel registry and the SUBSCRIBE, UNSUBSCRIBE and
//! PUBLISH command table entries.
//!
//! Each subscribed connection owns an unbounded channel. PUBLISH pushes a
//! message into every subscriber's channel and the connection task writes it to
//! its socket, so a slow reader never blocks the publisher.

use std::collections::HashMap;

use tokio::sync::mpsc::UnboundedSender;

use crate::commands::{special, SessionCmd, Spec};
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    special("subscribe", -2, SessionCmd::Subscribe),
    special("unsubscribe", -1, SessionCmd::Unsubscribe),
    special("publish", 3, SessionCmd::Publish),
];

/// Where a connection receives pushed messages.
pub type PushTx = UnboundedSender<Value>;

#[derive(Default)]
pub struct PubSub {
    channels: HashMap<Vec<u8>, HashMap<u64, PushTx>>,
}

impl PubSub {
    pub fn subscribe(&mut self, channel: &[u8], client: u64, tx: PushTx) {
        self.channels
            .entry(channel.to_vec())
            .or_default()
            .insert(client, tx);
    }

    /// Returns whether the client was subscribed.
    pub fn unsubscribe(&mut self, channel: &[u8], client: u64) -> bool {
        let Some(subs) = self.channels.get_mut(channel) else {
            return false;
        };
        let was = subs.remove(&client).is_some();
        if subs.is_empty() {
            self.channels.remove(channel);
        }
        was
    }

    /// Sends `message` to every subscriber of `channel` and returns how many
    /// received it. Subscribers whose connection has gone away are dropped.
    pub fn publish(&mut self, channel: &[u8], message: &[u8]) -> usize {
        let Some(subs) = self.channels.get_mut(channel) else {
            return 0;
        };
        let push = message_push(channel, message);
        subs.retain(|_, tx| tx.send(push.clone()).is_ok());
        let delivered = subs.len();
        if subs.is_empty() {
            self.channels.remove(channel);
        }
        delivered
    }

    pub fn subscriber_count(&self, channel: &[u8]) -> usize {
        self.channels.get(channel).map_or(0, HashMap::len)
    }

    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }
}

/// The array pushed to subscribers: `["message", channel, payload]`.
pub fn message_push(channel: &[u8], payload: &[u8]) -> Value {
    Value::Array(vec![
        Value::bulk("message"),
        Value::Bulk(channel.to_vec()),
        Value::Bulk(payload.to_vec()),
    ])
}

/// The acknowledgement for SUBSCRIBE and UNSUBSCRIBE: `[kind, channel, count]`
/// where `count` is how many channels the client is still subscribed to.
pub fn ack(kind: &str, channel: Option<&[u8]>, count: usize) -> Value {
    Value::Array(vec![
        Value::bulk(kind),
        channel.map_or(Value::Null, |c| Value::Bulk(c.to_vec())),
        Value::Integer(count as i64),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc::unbounded_channel;

    #[test]
    fn publish_reaches_every_subscriber() {
        let mut ps = PubSub::default();
        let (tx1, mut rx1) = unbounded_channel();
        let (tx2, mut rx2) = unbounded_channel();
        let (tx3, mut rx3) = unbounded_channel();
        ps.subscribe(b"news", 1, tx1);
        ps.subscribe(b"news", 2, tx2);
        ps.subscribe(b"other", 3, tx3);
        assert_eq!(ps.subscriber_count(b"news"), 2);
        assert_eq!(ps.publish(b"news", b"hello"), 2);
        let want = message_push(b"news", b"hello");
        assert_eq!(rx1.try_recv().unwrap(), want);
        assert_eq!(rx2.try_recv().unwrap(), want);
        assert!(rx3.try_recv().is_err());
    }

    #[test]
    fn publish_to_nobody_returns_zero() {
        let mut ps = PubSub::default();
        assert_eq!(ps.publish(b"empty", b"x"), 0);
    }

    #[test]
    fn unsubscribe_stops_delivery_and_prunes_channel() {
        let mut ps = PubSub::default();
        let (tx, mut rx) = unbounded_channel();
        ps.subscribe(b"c", 1, tx);
        assert!(ps.unsubscribe(b"c", 1));
        assert!(!ps.unsubscribe(b"c", 1));
        assert!(!ps.unsubscribe(b"never", 1));
        assert_eq!(ps.channel_count(), 0);
        assert_eq!(ps.publish(b"c", b"x"), 0);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn closed_receivers_are_pruned_on_publish() {
        let mut ps = PubSub::default();
        let (tx1, rx1) = unbounded_channel();
        let (tx2, _rx2) = unbounded_channel();
        ps.subscribe(b"c", 1, tx1);
        ps.subscribe(b"c", 2, tx2);
        drop(rx1);
        assert_eq!(ps.publish(b"c", b"x"), 1);
        assert_eq!(ps.subscriber_count(b"c"), 1);
    }

    #[test]
    fn channel_disappears_when_every_receiver_closed() {
        let mut ps = PubSub::default();
        let (tx, rx) = unbounded_channel();
        ps.subscribe(b"c", 1, tx);
        drop(rx);
        assert_eq!(ps.publish(b"c", b"x"), 0);
        assert_eq!(ps.channel_count(), 0);
    }

    #[test]
    fn replies_have_the_documented_shape() {
        assert_eq!(
            ack("subscribe", Some(b"a"), 2),
            Value::Array(vec![
                Value::bulk("subscribe"),
                Value::bulk("a"),
                Value::Integer(2)
            ])
        );
        assert_eq!(
            ack("unsubscribe", None, 0),
            Value::Array(vec![
                Value::bulk("unsubscribe"),
                Value::Null,
                Value::Integer(0)
            ])
        );
    }
}

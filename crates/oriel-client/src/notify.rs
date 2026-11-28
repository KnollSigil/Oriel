//! Shows remote apps' desktop notifications with the local desktop's notification service
//! (`org.freedesktop.Notifications`), and reports closes and invoked actions back.
//!
//! The server and the local service number notifications independently, so the bridge
//! maps between the two. When the connection ends, the bridge withdraws the notifications
//! it posted: the server has already told the apps they are gone, so their actions would
//! go nowhere.

use std::collections::HashMap;
use std::time::Duration;

use futures_util::StreamExt;
use oriel_proto::{ControlMessage, NotificationIcon, RemoteNotification};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use zbus::zvariant::{StructureBuilder, Value};

const BUS_NAME: &str = "org.freedesktop.Notifications";
const OBJECT_PATH: &str = "/org/freedesktop/Notifications";
const INTERFACE: &str = "org.freedesktop.Notifications";

/// How long a call to the local notification service may take before the notification
/// counts as not shown.
const CALL_TIMEOUT: Duration = Duration::from_secs(10);
/// Largest side of an icon file decoded for the local service.
const ICON_SIZE: u32 = 128;
/// `NotificationClosed` reasons.
const CLOSED_BY_CALL: u32 = 3;
const CLOSED_UNDEFINED: u32 = 4;

/// Start the bridge. Send it the server's [`ControlMessage::Notification`] and
/// [`ControlMessage::CloseNotification`] messages; it sends the client's replies to
/// `to_server`. Dropping the returned sender withdraws what it showed and stops it.
pub fn spawn_notification_bridge(
    to_server: mpsc::UnboundedSender<ControlMessage>,
) -> mpsc::UnboundedSender<ControlMessage> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(run(rx, to_server));
    tx
}

struct Local {
    proxy: zbus::Proxy<'static>,
    markup: bool,
}

async fn connect() -> zbus::Result<(Local, zbus::proxy::SignalStream<'static>)> {
    let conn = zbus::Connection::session().await?;
    let proxy = zbus::Proxy::new_owned(conn, BUS_NAME, OBJECT_PATH, INTERFACE).await?;
    // One stream for every signal keeps them in order: `ActivationToken` comes right before
    // the `ActionInvoked` it belongs to.
    let signals = proxy.receive_all_signals().await?;
    let caps: Vec<String> = tokio::time::timeout(CALL_TIMEOUT, proxy.call("GetCapabilities", &()))
        .await
        .map_err(|_| zbus::Error::Failure("GetCapabilities timed out".into()))??;
    let markup = caps.iter().any(|c| c == "body-markup");
    Ok((Local { proxy, markup }, signals))
}

async fn run(
    mut rx: mpsc::UnboundedReceiver<ControlMessage>,
    to_server: mpsc::UnboundedSender<ControlMessage>,
) {
    let reply = |msg: ControlMessage| {
        let _ = to_server.send(msg);
    };
    // Connect on the first notification, so sessions that never see one never connect.
    let Some(first) = rx.recv().await else {
        return;
    };
    let (local, mut signals) = match connect().await {
        Ok(parts) => parts,
        Err(err) => {
            warn!(error = %err, "no local notification service; remote notifications are not shown");
            // Tell the apps their notifications are gone, so none waits on them.
            let mut msg = Some(first);
            while let Some(m) = msg {
                if let ControlMessage::Notification(RemoteNotification { id, .. })
                | ControlMessage::CloseNotification { id } = m
                {
                    reply(ControlMessage::NotificationClosed {
                        id,
                        reason: CLOSED_UNDEFINED,
                    });
                }
                msg = rx.recv().await;
            }
            return;
        }
    };
    info!(
        markup = local.markup,
        "showing remote notifications with the local notification service"
    );

    let mut ids = IdMap::default();
    // The latest activation token per local notification, until its action arrives.
    let mut tokens: HashMap<u32, String> = HashMap::new();
    let mut pending = Some(first);
    loop {
        let msg = match pending.take() {
            Some(msg) => msg,
            None => tokio::select! {
                msg = rx.recv() => match msg {
                    Some(msg) => msg,
                    None => break,
                },
                Some(signal) = signals.next() => {
                    handle_signal(&signal, &mut ids, &mut tokens, &reply);
                    continue;
                }
            },
        };
        match msg {
            ControlMessage::Notification(note) if ids.was_closed(note.id) => {
                // An update that crossed our report of its close: the app was told it is
                // closed, so showing it again would leave a notification nothing answers.
                debug!(id = note.id, "dropping an update of a closed notification");
            }
            ControlMessage::Notification(note) => {
                let id = note.id;
                let replaces = ids.local(id).unwrap_or(0);
                match show(&local, &note, replaces).await {
                    Ok(local_id) => ids.insert(id, local_id),
                    Err(err) => {
                        warn!(error = %err, "local notification service failed to show a notification");
                        ids.remove_remote(id);
                        reply(ControlMessage::NotificationClosed {
                            id,
                            reason: CLOSED_UNDEFINED,
                        });
                    }
                }
            }
            ControlMessage::CloseNotification { id } => match ids.local(id) {
                // The local service reports it closed (reason 3), and we pass that on.
                Some(local_id) => {
                    if let Err(err) = close(&local, local_id).await {
                        debug!(error = %err, "failed to close a local notification");
                        ids.remove_remote(id);
                        reply(ControlMessage::NotificationClosed {
                            id,
                            reason: CLOSED_BY_CALL,
                        });
                    }
                }
                None => reply(ControlMessage::NotificationClosed {
                    id,
                    reason: CLOSED_BY_CALL,
                }),
            },
            other => debug!(?other, "notification bridge ignores message"),
        }
    }

    for local_id in ids.local_ids() {
        let _ = close(&local, local_id).await;
    }
}

/// Pass on a signal of the local notification service.
fn handle_signal(
    signal: &zbus::Message,
    ids: &mut IdMap,
    tokens: &mut HashMap<u32, String>,
    reply: &impl Fn(ControlMessage),
) {
    let header = signal.header();
    let Some(member) = header.member() else {
        return;
    };
    let body = signal.body();
    match member.as_str() {
        "NotificationClosed" => match body.deserialize::<(u32, u32)>() {
            Ok((local_id, reason)) => {
                tokens.remove(&local_id);
                if let Some(id) = ids.remove_local(local_id) {
                    reply(ControlMessage::NotificationClosed { id, reason });
                }
            }
            Err(err) => debug!(error = %err, "malformed NotificationClosed"),
        },
        "ActivationToken" => match body.deserialize::<(u32, String)>() {
            Ok((local_id, token)) if ids.remote(local_id).is_some() && token.len() <= 4096 => {
                tokens.insert(local_id, token);
            }
            Ok(_) => {}
            Err(err) => debug!(error = %err, "malformed ActivationToken"),
        },
        "ActionInvoked" => match body.deserialize::<(u32, String)>() {
            Ok((local_id, action_key)) => {
                let activation_token = tokens.remove(&local_id);
                if let Some(id) = ids.remote(local_id) {
                    reply(ControlMessage::NotificationAction {
                        id,
                        action_key,
                        activation_token,
                    });
                }
            }
            Err(err) => debug!(error = %err, "malformed ActionInvoked"),
        },
        _ => {}
    }
}

async fn call<R>(
    local: &Local,
    method: &str,
    body: &(impl serde::Serialize + zbus::zvariant::DynamicType),
) -> zbus::Result<R>
where
    R: for<'d> zbus::zvariant::DynamicDeserialize<'d>,
{
    tokio::time::timeout(CALL_TIMEOUT, local.proxy.call(method, body))
        .await
        .map_err(|_| zbus::Error::Failure(format!("{method} timed out")))?
}

async fn close(local: &Local, local_id: u32) -> zbus::Result<()> {
    call(local, "CloseNotification", &(local_id,)).await
}

async fn show(local: &Local, note: &RemoteNotification, replaces: u32) -> zbus::Result<u32> {
    let mut hints: HashMap<&str, Value<'_>> = HashMap::new();
    hints.insert("urgency", Value::U8(note.urgency.min(2)));
    if let Some(category) = &note.category {
        hints.insert("category", Value::from(category.as_str()));
    }
    for (name, set) in [
        ("resident", note.resident),
        ("transient", note.transient),
        ("suppress-sound", note.suppress_sound),
    ] {
        if set {
            hints.insert(name, Value::Bool(true));
        }
    }
    if let Some(image) = note.icon.as_ref().and_then(image_data) {
        hints.insert("image-data", image);
    }
    let body = if local.markup {
        note.body.clone()
    } else {
        oriel_proto::strip_notification_markup(&note.body)
    };
    let actions: Vec<&str> = note
        .actions
        .iter()
        .flat_map(|(key, label)| [key.as_str(), label.as_str()])
        .collect();
    let app_name = if note.app_name.is_empty() {
        "Remote app"
    } else {
        note.app_name.as_str()
    };
    call(
        local,
        "Notify",
        &(
            app_name,
            replaces,
            "",
            note.summary.as_str(),
            body,
            actions,
            hints,
            note.expire_timeout,
        ),
    )
    .await
}

/// `icon` as an `image-data` hint, `(iiibiiay)`.
fn image_data(icon: &NotificationIcon) -> Option<Value<'static>> {
    if !icon.is_valid() {
        return None;
    }
    let (width, height, data) = match icon {
        NotificationIcon::Rgba {
            width,
            height,
            data,
        } => (*width, *height, data.clone()),
        NotificationIcon::Encoded { data, .. } => crate::icon::decode_icon_rgba(data, ICON_SIZE)?,
    };
    let structure = StructureBuilder::new()
        .add_field(i32::try_from(width).ok()?)
        .add_field(i32::try_from(height).ok()?)
        .add_field(i32::try_from(width * 4).ok()?)
        .add_field(true)
        .add_field(8i32)
        .add_field(4i32)
        .add_field(data)
        .build()
        .ok()?;
    Some(Value::from(structure))
}

/// Server notification ids and the local service's ids for the same notifications.
#[derive(Default)]
struct IdMap {
    to_local: HashMap<u32, u32>,
    to_remote: HashMap<u32, u32>,
    /// Server ids reported closed lately, most recent last.
    closed: std::collections::VecDeque<u32>,
}

/// How many closed ids [`IdMap`] remembers.
const REMEMBERED_CLOSED: usize = 256;

impl IdMap {
    fn insert(&mut self, remote: u32, local: u32) {
        if let Some(old) = self.to_local.insert(remote, local) {
            if old != local {
                self.to_remote.remove(&old);
            }
        }
        if let Some(old) = self.to_remote.insert(local, remote) {
            if old != remote {
                self.to_local.remove(&old);
            }
        }
    }

    fn local(&self, remote: u32) -> Option<u32> {
        self.to_local.get(&remote).copied()
    }

    fn remote(&self, local: u32) -> Option<u32> {
        self.to_remote.get(&local).copied()
    }

    fn remove_local(&mut self, local: u32) -> Option<u32> {
        let remote = self.to_remote.remove(&local)?;
        self.to_local.remove(&remote);
        self.remember_closed(remote);
        Some(remote)
    }

    fn remove_remote(&mut self, remote: u32) {
        if let Some(local) = self.to_local.remove(&remote) {
            self.to_remote.remove(&local);
        }
        self.remember_closed(remote);
    }

    fn remember_closed(&mut self, remote: u32) {
        if self.closed.len() >= REMEMBERED_CLOSED {
            self.closed.pop_front();
        }
        self.closed.push_back(remote);
    }

    /// Whether server id `remote` was reported closed and not shown since. The server
    /// gives a new notification a new id, so an id it sends again is an update.
    fn was_closed(&self, remote: u32) -> bool {
        !self.to_local.contains_key(&remote) && self.closed.contains(&remote)
    }

    fn local_ids(&self) -> Vec<u32> {
        self.to_remote.keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_markup_keeps_text_and_decodes_entities() {
        use oriel_proto::strip_notification_markup as strip_markup;
        assert_eq!(
            strip_markup("<b>Build</b> done: <a href=\"x\">a &lt; b &amp;&amp; c</a>"),
            "Build done: a < b && c"
        );
        assert_eq!(strip_markup("&amp;lt;"), "&lt;");
    }

    #[test]
    fn id_map_follows_replacements_and_closes() {
        let mut ids = IdMap::default();
        ids.insert(1, 10);
        ids.insert(2, 20);
        // The local service may give a replaced notification a new id.
        ids.insert(1, 11);
        assert_eq!(ids.local(1), Some(11));
        assert_eq!(ids.remote(10), None);
        assert_eq!(ids.remove_local(11), Some(1));
        assert_eq!(ids.local(1), None);
        ids.remove_remote(2);
        assert!(ids.local_ids().is_empty());
        // Updates crossing a close are recognised; a server id shown again is not closed.
        assert!(ids.was_closed(1) && ids.was_closed(2) && !ids.was_closed(3));
        ids.insert(2, 21);
        assert!(!ids.was_closed(2));
    }

    #[test]
    fn image_data_packs_rgba_pixels() {
        let icon = NotificationIcon::Rgba {
            width: 1,
            height: 1,
            data: vec![1, 2, 3, 4],
        };
        let Some(Value::Structure(s)) = image_data(&icon) else {
            panic!("expected a structure");
        };
        assert_eq!(s.signature().to_string(), "(iiibiiay)");
    }
}

//! KWin input injection over libei (`org.kde.KWin.EIS.RemoteDesktop` + `reis`).
//!
//! Opens a single persistent EIS sender connection to KWin over D-Bus (`connectToEIS`),
//! binds pointer-absolute, button, scroll and keyboard capabilities, and tracks pressed
//! buttons/keys so everything can be cleanly released if the remote client disconnects.

use std::collections::{HashMap, HashSet};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use reis::ei;
use reis::PendingRequestResult;
use tracing::{debug, trace, warn};

/// Capability bitmask passed to `org.kde.KWin.EIS.RemoteDesktop.connectToEIS`:
/// pointer (1) | keyboard (2) | touch (4) = 7.
const KWIN_EIS_CAPABILITIES: i32 = 7;

const WANTED_SEAT_INTERFACES: &[&str] = &[
    "ei_pointer_absolute",
    "ei_button",
    "ei_keyboard",
    "ei_scroll",
];

const HANDSHAKE_INTERFACES: &[&str] = &[
    "ei_callback",
    "ei_connection",
    "ei_seat",
    "ei_device",
    "ei_pingpong",
    "ei_pointer_absolute",
    "ei_button",
    "ei_keyboard",
    "ei_scroll",
    "ei_pointer",
];

#[derive(Default)]
struct DeviceState {
    ifaces: HashMap<String, reis::Object>,
    resumed: bool,
    emulating: bool,
}

/// Persistent libei sender client connected to KWin's `RemoteDesktop` EIS server.
pub struct KwinEisInput {
    ctx: ei::Context,
    seat_caps: HashMap<ei::Seat, Vec<(String, u64)>>,
    devices: HashMap<ei::Device, DeviceState>,
    serial: u32,
    seq: u32,
    t0: Instant,
    pressed_buttons: HashSet<u32>,
    pressed_keys: HashSet<u32>,
}

impl KwinEisInput {
    /// Connect to `org.kde.KWin`'s EIS endpoint on `dbus_address` and complete the initial
    /// libei handshake so pointer and keyboard devices are resumed and ready.
    pub fn connect(dbus_address: &str) -> Result<Self> {
        let bus = zbus::blocking::connection::Builder::address(dbus_address)
            .with_context(|| format!("invalid KWin D-Bus address: {dbus_address}"))?
            .build()
            .with_context(|| format!("failed to connect to KWin D-Bus at {dbus_address}"))?;

        let reply = bus
            .call_method(
                Some("org.kde.KWin"),
                "/org/kde/KWin/EIS/RemoteDesktop",
                Some("org.kde.KWin.EIS.RemoteDesktop"),
                "connectToEIS",
                &(KWIN_EIS_CAPABILITIES,),
            )
            .context("org.kde.KWin.EIS.RemoteDesktop.connectToEIS failed")?;
        let (fd, cookie): (zbus::zvariant::OwnedFd, i32) = reply
            .body()
            .deserialize()
            .context("failed to decode connectToEIS reply")?;
        debug!(cookie, "connected to KWin EIS RemoteDesktop");

        let stream = UnixStream::from(OwnedFd::from(fd));
        stream
            .set_nonblocking(true)
            .context("failed to set EIS socket nonblocking")?;
        let ctx = ei::Context::new(stream).context("failed to create libei context")?;
        let _ = ctx.flush();

        let mut input = Self {
            ctx,
            seat_caps: HashMap::new(),
            devices: HashMap::new(),
            serial: 0,
            seq: 1,
            t0: Instant::now(),
            pressed_buttons: HashSet::new(),
            pressed_keys: HashSet::new(),
        };

        // Pump briefly until KWin resumes at least one pointer and keyboard device.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            input.pump_events();
            if input.has_iface::<ei::PointerAbsolute>() && input.has_iface::<ei::Keyboard>() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        if !input.has_iface::<ei::PointerAbsolute>() || !input.has_iface::<ei::Keyboard>() {
            warn!(
                pointer = input.has_iface::<ei::PointerAbsolute>(),
                keyboard = input.has_iface::<ei::Keyboard>(),
                "KWin EIS devices not all resumed within startup window; continuing"
            );
        }

        Ok(input)
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.ctx.as_raw_fd()
    }

    /// Read and process any pending EIS events (pings, device resumes/pauses, seat updates).
    pub fn pump_events(&mut self) {
        let _ = self.ctx.read();
        while let Some(res) = self.ctx.pending_event() {
            let PendingRequestResult::Request(ev) = res else {
                continue;
            };
            match ev {
                ei::Event::Handshake(h, ei::handshake::Event::HandshakeVersion { .. }) => {
                    h.handshake_version(1);
                    h.name("oriel-server");
                    h.context_type(ei::handshake::ContextType::Sender);
                    for iface in HANDSHAKE_INTERFACES {
                        h.interface_version(iface, 1);
                    }
                    h.finish();
                }
                ei::Event::Handshake(_, ei::handshake::Event::Connection { serial, .. }) => {
                    self.serial = serial;
                }
                ei::Event::Connection(_, ei::connection::Event::Ping { ping }) => {
                    ping.done(0);
                }
                ei::Event::Seat(seat, ei::seat::Event::Capability { mask, interface }) => {
                    trace!(%interface, mask, "EIS seat capability");
                    self.seat_caps
                        .entry(seat)
                        .or_default()
                        .push((interface, mask));
                }
                ei::Event::Seat(seat, ei::seat::Event::Done) => {
                    let mask = self
                        .seat_caps
                        .get(&seat)
                        .map(|caps| {
                            caps.iter()
                                .filter(|(iface, _)| {
                                    WANTED_SEAT_INTERFACES.contains(&iface.as_str())
                                })
                                .fold(0u64, |acc, (_, bit)| acc | bit)
                        })
                        .unwrap_or(0);
                    debug!(mask, "binding KWin EIS seat capabilities");
                    seat.bind(mask);
                }
                ei::Event::Seat(_, ei::seat::Event::Device { device }) => {
                    self.devices.entry(device).or_default();
                }
                ei::Event::Device(dev, ev) => {
                    let state = self.devices.entry(dev).or_default();
                    match ev {
                        ei::device::Event::Interface { object } => {
                            state.ifaces.insert(object.interface().to_owned(), object);
                        }
                        ei::device::Event::Resumed { serial } => {
                            self.serial = serial;
                            state.resumed = true;
                            debug!(
                                ifaces = ?state.ifaces.keys().collect::<Vec<_>>(),
                                "KWin EIS device resumed"
                            );
                        }
                        ei::device::Event::Paused { serial } => {
                            self.serial = serial;
                            state.resumed = false;
                            state.emulating = false;
                            debug!("KWin EIS device paused");
                        }
                        ei::device::Event::Region {
                            offset_x,
                            offset_y,
                            width,
                            hight,
                            scale,
                            ..
                        } => {
                            debug!(
                                offset_x,
                                offset_y,
                                width,
                                height = hight,
                                scale,
                                "KWin EIS pointer region"
                            );
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        let _ = self.ctx.flush();
    }

    fn has_iface<T: reis::Interface>(&self) -> bool {
        self.devices
            .values()
            .any(|d| d.resumed && d.ifaces.contains_key(T::NAME))
    }

    fn with_iface<T: reis::Interface>(&mut self, f: impl FnOnce(&T)) {
        self.pump_events();
        let serial = self.serial;
        let now_us = self.t0.elapsed().as_micros() as u64;
        let Some((dev, data)) = self
            .devices
            .iter_mut()
            .find(|(_, d)| d.resumed && d.ifaces.contains_key(T::NAME))
        else {
            trace!(iface = T::NAME, "no resumed KWin EIS device for interface");
            return;
        };
        if !data.emulating {
            dev.start_emulating(serial, self.seq);
            self.seq = self.seq.wrapping_add(1);
            data.emulating = true;
        }
        if let Some(iface) = data
            .ifaces
            .get(T::NAME)
            .and_then(|o| o.clone().downcast::<T>())
        {
            f(&iface);
            dev.frame(serial, now_us);
            let _ = self.ctx.flush();
        }
    }

    /// Move the pointer to KWin logical screen coordinates `(x, y)`.
    pub fn pointer_motion_abs(&mut self, x: f64, y: f64) {
        self.with_iface::<ei::PointerAbsolute>(|p| p.motion_absolute(x as f32, y as f32));
    }

    /// Press or release Linux evdev pointer button `button`.
    pub fn pointer_button(&mut self, button: u32, pressed: bool) {
        if pressed {
            self.pressed_buttons.insert(button);
        } else {
            self.pressed_buttons.remove(&button);
        }
        let state = if pressed {
            ei::button::ButtonState::Press
        } else {
            ei::button::ButtonState::Released
        };
        self.with_iface::<ei::Button>(|b| b.button(button, state));
    }

    /// Inject smooth scroll deltas `(dx, dy)` at the current pointer position.
    pub fn pointer_scroll(&mut self, dx: f64, dy: f64) {
        self.with_iface::<ei::Scroll>(|s| s.scroll(dx as f32, dy as f32));
    }

    /// Press or release Linux evdev key `keycode`.
    pub fn key(&mut self, keycode: u32, pressed: bool) {
        if pressed {
            self.pressed_keys.insert(keycode);
        } else {
            self.pressed_keys.remove(&keycode);
        }
        let state = if pressed {
            ei::keyboard::KeyState::Press
        } else {
            ei::keyboard::KeyState::Released
        };
        self.with_iface::<ei::Keyboard>(|kb| kb.key(keycode, state));
    }

    /// Release every currently depressed button and key (called when a display client leaves).
    pub fn release_all(&mut self) {
        let buttons: Vec<u32> = self.pressed_buttons.drain().collect();
        for btn in buttons {
            self.with_iface::<ei::Button>(|b| b.button(btn, ei::button::ButtonState::Released));
        }
        let keys: Vec<u32> = self.pressed_keys.drain().collect();
        for key in keys {
            self.with_iface::<ei::Keyboard>(|kb| kb.key(key, ei::keyboard::KeyState::Released));
        }
    }
}

impl Drop for KwinEisInput {
    fn drop(&mut self) {
        self.release_all();
    }
}

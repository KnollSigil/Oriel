//! End-to-end Wayland tablet-v2 (`zwp_tablet_manager_v2`) integration test against the
//! real headless Smithay compositor, running in its own process to avoid `XDG_RUNTIME_DIR`
//! contention with `audio::tests::isolated_pipewire_captures_per_app_playback`.

use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use oriel_proto::{
    TabletToolFrame, TabletToolType, MAX_TABLET_EVENTS_PER_FRAME, MAX_TABLET_STR_LEN,
    TABLET_CAP_DISTANCE, TABLET_CAP_PRESSURE, TABLET_CAP_ROTATION, TABLET_CAP_SLIDER,
    TABLET_CAP_TILT, TABLET_CAP_WHEEL,
};
use oriel_server::compositor::{start_compositor, CompositorCommand, CompositorEvent};
use oriel_server::gpu::GpuMode;
use tokio::sync::mpsc;
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_pointer, wl_registry, wl_seat, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{event_created_child, Connection, Dispatch, QueueHandle, WEnum};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1, wp_cursor_shape_manager_v1,
};
use wayland_protocols::wp::tablet::zv2::client::{
    zwp_tablet_manager_v2, zwp_tablet_seat_v2, zwp_tablet_tool_v2, zwp_tablet_v2,
};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

struct PrivateRuntimeDir(PathBuf);

impl PrivateRuntimeDir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("oriel-tablet-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&p)
            .unwrap();
        std::env::set_var("XDG_RUNTIME_DIR", &p);
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for PrivateRuntimeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn create_shm_buffer(
    shm: &wl_shm::WlShm,
    qh: &QueueHandle<TabletTestClient>,
    rt_dir: &Path,
    w: i32,
    h: i32,
) -> (wl_buffer::WlBuffer, wl_shm_pool::WlShmPool) {
    use std::os::fd::AsFd;
    let len = (w * h * 4) as usize;
    let path = rt_dir.join(format!("shm-{}-{}", std::process::id(), w));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .unwrap();
    let _ = std::fs::remove_file(&path);
    file.set_len(len as u64).unwrap();
    let pool = shm.create_pool(file.as_fd(), len as i32, qh, ());
    let buffer = pool.create_buffer(0, w, h, w * 4, wl_shm::Format::Argb8888, qh, ());
    (buffer, pool)
}

#[derive(Default)]
struct TabletTestClient {
    bind_tablet: bool,
    bind_pointer: bool,
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    seat: Option<wl_seat::WlSeat>,
    pointer: Option<wl_pointer::WlPointer>,
    tablet_mgr: Option<zwp_tablet_manager_v2::ZwpTabletManagerV2>,
    tablet_seat: Option<zwp_tablet_seat_v2::ZwpTabletSeatV2>,
    cursor_shape_mgr: Option<wp_cursor_shape_manager_v1::WpCursorShapeManagerV1>,
    cursor_shape_dev: Option<wp_cursor_shape_device_v1::WpCursorShapeDeviceV1>,
    tablet: Option<zwp_tablet_v2::ZwpTabletV2>,
    tool: Option<zwp_tablet_tool_v2::ZwpTabletToolV2>,
    tablet_events: Vec<String>,
    pointer_events: Vec<String>,
    last_proximity_serial: Option<u32>,
    configured: bool,
}

impl Dispatch<wl_registry::WlRegistry, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        reg: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(reg.bind(name, version.min(4), qh, ()));
                }
                "wl_shm" => {
                    state.shm = Some(reg.bind(name, version.min(1), qh, ()));
                }
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(reg.bind(name, version.min(2), qh, ()));
                }
                "wl_seat" => {
                    state.seat = Some(reg.bind(name, version.min(5), qh, ()));
                }
                "zwp_tablet_manager_v2" if state.bind_tablet => {
                    state.tablet_mgr = Some(reg.bind(name, version.min(1), qh, ()));
                }
                "wp_cursor_shape_manager_v1" if state.bind_tablet => {
                    state.cursor_shape_mgr = Some(reg.bind(name, version.min(2), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wl_compositor::WlCompositor,
        _: wl_compositor::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_surface::WlSurface, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wl_surface::WlSurface,
        _: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_shm::WlShm, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wl_shm::WlShm,
        _: wl_shm::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_shm_pool::WlShmPool, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wl_shm_pool::WlShmPool,
        _: wl_shm_pool::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_buffer::WlBuffer, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        _: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<xdg_wm_base::XdgWmBase, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        wm: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm.pong(serial);
        }
    }
}
impl Dispatch<xdg_surface::XdgSurface, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        xs: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xs.ack_configure(serial);
            state.configured = true;
        }
    }
}
impl Dispatch<xdg_toplevel::XdgToplevel, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        _: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_seat::WlSeat, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if state.bind_pointer
                && state.pointer.is_none()
                && caps.contains(wl_seat::Capability::Pointer)
            {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}
impl Dispatch<wl_pointer::WlPointer, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface_x,
                surface_y,
                ..
            } => {
                state
                    .pointer_events
                    .push(format!("enter({surface_x:.1},{surface_y:.1})"));
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state
                    .pointer_events
                    .push(format!("motion({surface_x:.1},{surface_y:.1})"));
            }
            wl_pointer::Event::Button {
                button,
                state: WEnum::Value(bs),
                ..
            } => {
                let p = bs == wl_pointer::ButtonState::Pressed;
                state
                    .pointer_events
                    .push(format!("button({button:#x},{p})"));
            }
            wl_pointer::Event::Leave { .. } => {
                state.pointer_events.push("leave".into());
            }
            _ => {}
        }
    }
}
impl Dispatch<zwp_tablet_manager_v2::ZwpTabletManagerV2, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &zwp_tablet_manager_v2::ZwpTabletManagerV2,
        _: zwp_tablet_manager_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<zwp_tablet_seat_v2::ZwpTabletSeatV2, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        _: &zwp_tablet_seat_v2::ZwpTabletSeatV2,
        event: zwp_tablet_seat_v2::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_seat_v2::Event::TabletAdded { id } => {
                state.tablet_events.push("tablet_added".into());
                state.tablet = Some(id);
            }
            zwp_tablet_seat_v2::Event::ToolAdded { id } => {
                state.tablet_events.push("tool_added".into());
                if let Some(mgr) = &state.cursor_shape_mgr {
                    state.cursor_shape_dev = Some(mgr.get_tablet_tool_v2(&id, qh, ()));
                }
                state.tool = Some(id);
            }
            _ => {}
        }
    }

    event_created_child!(TabletTestClient, zwp_tablet_seat_v2::ZwpTabletSeatV2, [
        zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (zwp_tablet_v2::ZwpTabletV2, ()),
        zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (zwp_tablet_tool_v2::ZwpTabletToolV2, ()),
    ]);
}
impl Dispatch<zwp_tablet_v2::ZwpTabletV2, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        _: &zwp_tablet_v2::ZwpTabletV2,
        event: zwp_tablet_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_v2::Event::Name { name } => {
                state.tablet_events.push(format!("tablet_name({name})"));
            }
            zwp_tablet_v2::Event::Id { vid, pid } => {
                state
                    .tablet_events
                    .push(format!("tablet_id({vid:#x},{pid:#x})"));
            }
            zwp_tablet_v2::Event::Path { path } => {
                state.tablet_events.push(format!("tablet_path({path})"));
            }
            zwp_tablet_v2::Event::Done => {
                state.tablet_events.push("tablet_done".into());
            }
            zwp_tablet_v2::Event::Removed => {
                state.tablet_events.push("tablet_removed".into());
            }
            _ => {}
        }
    }
}
impl Dispatch<zwp_tablet_tool_v2::ZwpTabletToolV2, ()> for TabletTestClient {
    fn event(
        state: &mut Self,
        _: &zwp_tablet_tool_v2::ZwpTabletToolV2,
        event: zwp_tablet_tool_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_tool_v2::Event::Type {
                tool_type: WEnum::Value(ty),
            } => {
                state.tablet_events.push(format!("tool_type({ty:?})"));
            }
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                let s = ((hardware_serial_hi as u64) << 32) | (hardware_serial_lo as u64);
                state.tablet_events.push(format!("tool_serial({s:#x})"));
            }
            zwp_tablet_tool_v2::Event::HardwareIdWacom {
                hardware_id_hi,
                hardware_id_lo,
            } => {
                let id = ((hardware_id_hi as u64) << 32) | (hardware_id_lo as u64);
                state.tablet_events.push(format!("tool_wacom({id:#x})"));
            }
            zwp_tablet_tool_v2::Event::Capability {
                capability: WEnum::Value(cap),
            } => {
                state.tablet_events.push(format!("tool_cap({cap:?})"));
            }
            zwp_tablet_tool_v2::Event::Done => {
                state.tablet_events.push("tool_done".into());
            }
            zwp_tablet_tool_v2::Event::Removed => {
                state.tablet_events.push("tool_removed".into());
            }
            zwp_tablet_tool_v2::Event::ProximityIn { serial, .. } => {
                state.last_proximity_serial = Some(serial);
                state.tablet_events.push("prox_in".into());
            }
            zwp_tablet_tool_v2::Event::ProximityOut => {
                state.tablet_events.push("prox_out".into());
            }
            zwp_tablet_tool_v2::Event::Down { .. } => {
                state.tablet_events.push("down".into());
            }
            zwp_tablet_tool_v2::Event::Up => {
                state.tablet_events.push("up".into());
            }
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                state.tablet_events.push(format!("motion({x:.1},{y:.1})"));
            }
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                state.tablet_events.push(format!("pressure({pressure})"));
            }
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                state.tablet_events.push(format!("distance({distance})"));
            }
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                state
                    .tablet_events
                    .push(format!("tilt({tilt_x:.1},{tilt_y:.1})"));
            }
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                state.tablet_events.push(format!("rotation({degrees:.1})"));
            }
            zwp_tablet_tool_v2::Event::Slider { position } => {
                state.tablet_events.push(format!("slider({position})"));
            }
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                state
                    .tablet_events
                    .push(format!("wheel({degrees:.1},{clicks})"));
            }
            zwp_tablet_tool_v2::Event::Button {
                button,
                state: WEnum::Value(bs),
                ..
            } => {
                let p = bs == zwp_tablet_tool_v2::ButtonState::Pressed;
                state.tablet_events.push(format!("button({button:#x},{p})"));
            }
            zwp_tablet_tool_v2::Event::Frame { .. } => {
                state.tablet_events.push("frame".into());
            }
            _ => {}
        }
    }
}
impl Dispatch<wp_cursor_shape_manager_v1::WpCursorShapeManagerV1, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
        _: wp_cursor_shape_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wp_cursor_shape_device_v1::WpCursorShapeDeviceV1, ()> for TabletTestClient {
    fn event(
        _: &mut Self,
        _: &wp_cursor_shape_device_v1::WpCursorShapeDeviceV1,
        _: wp_cursor_shape_device_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

#[test]
fn tablet_native_delivery_cursor_and_pointer_fallback() {
    let rt_dir = PrivateRuntimeDir::new();
    let (handle, mut event_rx, _exited) =
        start_compositor(Vec::new(), false, GpuMode::Disabled).unwrap();
    let sock_path = rt_dir.path().join(&handle.socket_name);

    let drain_for = |event_rx: &mut mpsc::UnboundedReceiver<CompositorEvent>,
                     ms: u64|
     -> Vec<CompositorEvent> {
        let deadline = Instant::now() + Duration::from_millis(ms);
        let mut out = Vec::new();
        while Instant::now() < deadline {
            match event_rx.try_recv() {
                Ok(ev) => out.push(ev),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        out
    };

    fn roundtrip_until(
        queue: &mut wayland_client::EventQueue<TabletTestClient>,
        client: &mut TabletTestClient,
        timeout_ms: u64,
        mut pred: impl FnMut(&TabletTestClient) -> bool,
    ) {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            queue.roundtrip(client).unwrap();
            if pred(client) || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    // --- Part 1: Native zwp_tablet_manager_v2 client ---
    {
        let stream = std::os::unix::net::UnixStream::connect(&sock_path).unwrap();
        let conn = Connection::from_socket(stream).unwrap();
        let mut queue = conn.new_event_queue::<TabletTestClient>();
        let qh = queue.handle();
        let _registry = conn.display().get_registry(&qh, ());

        let mut client = TabletTestClient {
            bind_tablet: true,
            bind_pointer: false,
            ..Default::default()
        };
        queue.roundtrip(&mut client).unwrap();
        assert!(
            client.tablet_mgr.is_some(),
            "server must advertise zwp_tablet_manager_v2"
        );
        let seat = client.seat.clone().unwrap();
        client.tablet_seat = Some(client.tablet_mgr.as_ref().unwrap().get_tablet_seat(
            &seat,
            &qh,
            (),
        ));

        let surf = client.compositor.as_ref().unwrap().create_surface(&qh, ());
        let xdg_surf = client
            .xdg_wm_base
            .as_ref()
            .unwrap()
            .get_xdg_surface(&surf, &qh, ());
        let _toplevel = xdg_surf.get_toplevel(&qh, ());
        surf.commit();
        queue.roundtrip(&mut client).unwrap();
        let (buf, _pool) =
            create_shm_buffer(client.shm.as_ref().unwrap(), &qh, rt_dir.path(), 200, 200);
        surf.attach(Some(&buf), 0, 0);
        surf.damage(0, 0, 200, 200);
        surf.commit();
        queue.roundtrip(&mut client).unwrap();

        let mut window_id = None;
        for ev in drain_for(&mut event_rx, 200) {
            if let CompositorEvent::WindowCreated { window_id: wid, .. } = ev {
                window_id = Some(wid);
            }
        }
        let wid = window_id.expect("WindowCreated event expected");

        // Add tablet (verify (vid, pid) order is preserved!) and tool.
        handle
            .cmd_tx
            .send(CompositorCommand::TabletAdded {
                tablet_id: 1,
                name: "Wacom Intuos Pro".into(),
                usb_id: Some((0x056a, 0x0357)),
                path: Some("/dev/input/event12".into()),
            })
            .unwrap();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolAdded {
                tool_id: 2,
                tool_type: TabletToolType::Pen,
                hardware_serial: 0x0102_0304_0506_0708,
                hardware_id_wacom: 0x802,
                capabilities: TABLET_CAP_TILT
                    | TABLET_CAP_PRESSURE
                    | TABLET_CAP_DISTANCE
                    | TABLET_CAP_ROTATION
                    | TABLET_CAP_SLIDER
                    | TABLET_CAP_WHEEL,
            })
            .unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.tablet_events.iter().any(|e| e == "tablet_done")
                && c.tablet_events.iter().any(|e| e == "tool_done")
        });

        assert!(client
            .tablet_events
            .iter()
            .any(|e| e == "tablet_name(Wacom Intuos Pro)"));
        assert!(
            client
                .tablet_events
                .iter()
                .any(|e| e == "tablet_id(0x56a,0x357)"),
            "expected (vid, pid) = (0x56a, 0x357), got: {:?}",
            client.tablet_events
        );
        assert!(client
            .tablet_events
            .iter()
            .any(|e| e == "tablet_path(/dev/input/event12)"));
        assert!(client.tablet_events.iter().any(|e| e == "tablet_done"));
        assert!(client.tablet_events.iter().any(|e| e == "tool_type(Pen)"));
        assert!(client
            .tablet_events
            .iter()
            .any(|e| e == "tool_serial(0x102030405060708)"));
        assert!(client
            .tablet_events
            .iter()
            .any(|e| e == "tool_wacom(0x802)"));
        assert!(client
            .tablet_events
            .iter()
            .any(|e| e == "tool_cap(Pressure)"));
        assert!(client.tablet_events.iter().any(|e| e == "tool_cap(Tilt)"));
        assert!(client.tablet_events.iter().any(|e| e == "tool_done"));
        client.tablet_events.clear();

        // Send full tool frame.
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolFrame(TabletToolFrame {
                tool_id: 2,
                proximity_in: Some((1, wid)),
                proximity_out: false,
                window_id: Some(wid),
                motion: Some((50.0, 60.0)),
                tip_events: vec![true, false],
                buttons: vec![(0x14b, true), (0x14b, false)],
                pressure: Some(32768),
                distance: Some(1234),
                tilt: Some((-10.0, 20.0)),
                rotation: Some(45.0),
                slider: Some(-4096),
                wheel: Some((15.0, 1)),
                time_ms: 100,
            }))
            .unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.tablet_events.iter().any(|e| e == "frame")
        });

        for expected in [
            "prox_in",
            "pressure(32768)",
            "distance(1234)",
            "tilt(-10.0,20.0)",
            "rotation(45.0)",
            "slider(-4096)",
            "wheel(15.0,1)",
            "motion(50.0,60.0)",
            "down",
            "up",
            "button(0x14b,true)",
            "button(0x14b,false)",
            "frame",
        ] {
            assert!(
                client.tablet_events.iter().any(|e| e == expected),
                "missing {expected} in {:?}",
                client.tablet_events
            );
        }

        // Cursor update via set_cursor(None) and wp_cursor_shape_device_v1::set_shape.
        let prox_serial = client.last_proximity_serial.unwrap();
        let tool = client.tool.as_ref().unwrap();
        tool.set_cursor(prox_serial, None, 0, 0);
        if let Some(dev) = &client.cursor_shape_dev {
            dev.set_shape(prox_serial, wp_cursor_shape_device_v1::Shape::Crosshair);
        }
        queue.roundtrip(&mut client).unwrap();
        let cursor_evs = drain_for(&mut event_rx, 150);
        assert!(
            cursor_evs.iter().any(|e| matches!(
                e,
                CompositorEvent::TabletToolCursorUpdate {
                    tool_id: 2,
                    visible: false,
                    ..
                }
            )),
            "expected hidden cursor update, got: {cursor_evs:?}"
        );
        assert!(
            cursor_evs.iter().any(|e| matches!(
                e,
                CompositorEvent::TabletToolCursorUpdate {
                    tool_id: 2,
                    visible: true,
                    shape_name,
                } if shape_name == "crosshair"
            )),
            "expected crosshair cursor update, got: {cursor_evs:?}"
        );

        // Oversized/NUL tablet metadata is sanitized, and duplicate/excess transitions are bounded.
        client.tablet_events.clear();
        let long_name = format!("Pad\0{}", "x".repeat(MAX_TABLET_STR_LEN + 50));
        handle
            .cmd_tx
            .send(CompositorCommand::TabletAdded {
                tablet_id: 9,
                name: long_name,
                usb_id: None,
                path: Some("\0".into()),
            })
            .unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.tablet_events.iter().any(|e| e == "tablet_done")
        });
        let added_name = client
            .tablet_events
            .iter()
            .find_map(|e| e.strip_prefix("tablet_name(")?.strip_suffix(')'))
            .expect("sanitized tablet_name expected");
        assert!(!added_name.is_empty());
        assert!(!added_name.contains('\0'));
        assert!(added_name.len() == MAX_TABLET_STR_LEN);
        assert!(added_name.starts_with("Padx"));
        assert!(
            !client
                .tablet_events
                .iter()
                .any(|e| e.starts_with("tablet_path(")),
            "empty NUL-only path must be dropped, got: {:?}",
            client.tablet_events
        );

        client.tablet_events.clear();
        let flood_tips: Vec<bool> = (0..(MAX_TABLET_EVENTS_PER_FRAME + 20))
            .map(|i| i % 2 == 0)
            .collect();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolFrame(TabletToolFrame {
                tool_id: 2,
                tip_events: flood_tips,
                buttons: vec![(0x14b, true), (0x14b, true), (0x14b, false), (0x14b, false)],
                time_ms: 150,
                ..Default::default()
            }))
            .unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.tablet_events.iter().any(|e| e == "frame")
        });
        let tip_count = client
            .tablet_events
            .iter()
            .filter(|e| *e == "down" || *e == "up")
            .count();
        assert_eq!(
            tip_count, MAX_TABLET_EVENTS_PER_FRAME,
            "alternating tip events must be capped to exactly {MAX_TABLET_EVENTS_PER_FRAME}, got {tip_count}"
        );
        assert_eq!(
            client
                .tablet_events
                .iter()
                .filter(|e| *e == "button(0x14b,true)")
                .count(),
            1,
            "duplicate native button press must be deduplicated: {:?}",
            client.tablet_events
        );
        assert_eq!(
            client
                .tablet_events
                .iter()
                .filter(|e| *e == "button(0x14b,false)")
                .count(),
            1,
            "duplicate native button release must be deduplicated: {:?}",
            client.tablet_events
        );

        // ReleaseInput sends proximity_out, tool.removed, and tablet.removed.
        client.tablet_events.clear();
        handle.cmd_tx.send(CompositorCommand::ReleaseInput).unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.tablet_events.iter().any(|e| e == "prox_out")
                && c.tablet_events.iter().any(|e| e == "tool_removed")
                && c.tablet_events.iter().any(|e| e == "tablet_removed")
        });
        assert!(
            client.tablet_events.iter().any(|e| e == "prox_out"),
            "expected prox_out on ReleaseInput, got: {:?}",
            client.tablet_events
        );
        assert!(
            client.tablet_events.iter().any(|e| e == "tool_removed"),
            "expected tool_removed on ReleaseInput, got: {:?}",
            client.tablet_events
        );
        assert!(
            client.tablet_events.iter().any(|e| e == "tablet_removed"),
            "expected tablet_removed on ReleaseInput, got: {:?}",
            client.tablet_events
        );
    }

    // --- Part 2: Pointer-only client fallback ---
    {
        let stream = std::os::unix::net::UnixStream::connect(&sock_path).unwrap();
        let conn = Connection::from_socket(stream).unwrap();
        let mut queue = conn.new_event_queue::<TabletTestClient>();
        let qh = queue.handle();
        let _registry = conn.display().get_registry(&qh, ());

        let mut client = TabletTestClient {
            bind_tablet: false,
            bind_pointer: true,
            ..Default::default()
        };
        queue.roundtrip(&mut client).unwrap();
        queue.roundtrip(&mut client).unwrap();
        assert!(client.pointer.is_some());

        let surf = client.compositor.as_ref().unwrap().create_surface(&qh, ());
        let xdg_surf = client
            .xdg_wm_base
            .as_ref()
            .unwrap()
            .get_xdg_surface(&surf, &qh, ());
        let _toplevel = xdg_surf.get_toplevel(&qh, ());
        surf.commit();
        queue.roundtrip(&mut client).unwrap();
        let (buf, _pool) =
            create_shm_buffer(client.shm.as_ref().unwrap(), &qh, rt_dir.path(), 200, 200);
        surf.attach(Some(&buf), 0, 0);
        surf.damage(0, 0, 200, 200);
        surf.commit();
        queue.roundtrip(&mut client).unwrap();

        let mut window_id = None;
        for ev in drain_for(&mut event_rx, 200) {
            if let CompositorEvent::WindowCreated { window_id: wid, .. } = ev {
                window_id = Some(wid);
            }
        }
        let wid = window_id.expect("WindowCreated event expected for pointer client");

        handle
            .cmd_tx
            .send(CompositorCommand::TabletAdded {
                tablet_id: 1,
                name: "Test Pad".into(),
                usb_id: None,
                path: None,
            })
            .unwrap();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolAdded {
                tool_id: 3,
                tool_type: TabletToolType::Pen,
                hardware_serial: 99,
                hardware_id_wacom: 0x802,
                capabilities: TABLET_CAP_PRESSURE,
            })
            .unwrap();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolFrame(TabletToolFrame {
                tool_id: 3,
                proximity_in: Some((1, wid)),
                proximity_out: false,
                window_id: Some(wid),
                motion: Some((40.0, 50.0)),
                tip_events: vec![true, false],
                buttons: vec![(0x14b, true), (0x14b, false)],
                pressure: Some(20000),
                time_ms: 200,
                ..Default::default()
            }))
            .unwrap();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolFrame(TabletToolFrame {
                tool_id: 3,
                proximity_out: true,
                time_ms: 210,
                ..Default::default()
            }))
            .unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.pointer_events.iter().any(|e| e == "leave")
        });

        for expected in [
            "enter(40.0,50.0)",
            "button(0x110,true)",
            "button(0x110,false)",
            "button(0x111,true)",
            "button(0x111,false)",
            "leave",
        ] {
            assert!(
                client.pointer_events.iter().any(|e| e == expected),
                "missing fallback pointer event {expected} in {:?}",
                client.pointer_events
            );
        }

        // Emulated tip_events + BTN_LEFT overlap must emit a single press and single release.
        client.pointer_events.clear();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolFrame(TabletToolFrame {
                tool_id: 3,
                proximity_in: Some((1, wid)),
                window_id: Some(wid),
                motion: Some((45.0, 55.0)),
                tip_events: vec![true],
                buttons: vec![(0x110, true)],
                time_ms: 220,
                ..Default::default()
            }))
            .unwrap();
        handle
            .cmd_tx
            .send(CompositorCommand::TabletToolFrame(TabletToolFrame {
                tool_id: 3,
                motion: Some((46.0, 56.0)),
                tip_events: vec![false],
                time_ms: 230,
                ..Default::default()
            }))
            .unwrap();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.pointer_events.iter().any(|e| e == "motion(46.0,56.0)")
        });
        assert_eq!(
            client
                .pointer_events
                .iter()
                .filter(|e| *e == "button(0x110,true)")
                .count(),
            1,
            "tip+BTN_LEFT overlap must emit only one press: {:?}",
            client.pointer_events
        );
        assert_eq!(
            client
                .pointer_events
                .iter()
                .filter(|e| *e == "button(0x110,false)")
                .count(),
            0,
            "releasing tip while BTN_LEFT is still held must not release BTN_LEFT: {:?}",
            client.pointer_events
        );

        // Closing the window mid-stroke releases BTN_LEFT cleanly once.
        _toplevel.destroy();
        xdg_surf.destroy();
        surf.destroy();
        roundtrip_until(&mut queue, &mut client, 500, |c| {
            c.pointer_events.iter().any(|e| e == "button(0x110,false)")
        });
        assert_eq!(
            client
                .pointer_events
                .iter()
                .filter(|e| *e == "button(0x110,false)")
                .count(),
            1,
            "window close mid-stroke must release BTN_LEFT once: {:?}",
            client.pointer_events
        );
    }
}

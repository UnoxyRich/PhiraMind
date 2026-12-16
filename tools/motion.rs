//! Build as a prpr example in the pinned upstream workspace. Training only.
//! Writes little-endian, 20-column float32 records. See phiramind/motion.py.
use anyhow::{bail, ensure, Context, Result};
use async_trait::async_trait;
use prpr::{
    core::{Chart, ChartExtra, JudgeLine, NoteKind, Vector},
    fs::FileSystem,
    parse::{parse_pec, parse_phigros, parse_rpe},
};
use std::{
    any::Any,
    env,
    io::{self, Read, Write},
};

const DEFAULT_ASPECT: f32 = 16. / 9.;
const FPS: f64 = 60.;
const MAX_RECORDS: usize = 1_200_000;

// The offline teacher never loads chart scripts, shader files, songs or artwork.
#[derive(Clone)]
struct Empty;
#[async_trait]
impl FileSystem for Empty {
    async fn load_file(&mut self, _: &str) -> Result<Vec<u8>> {
        bail!("no auxiliary files")
    }
    async fn exists(&mut self, _: &str) -> Result<bool> {
        Ok(false)
    }
    fn list_root(&self) -> Result<Vec<String>> {
        Ok(vec![])
    }
    fn clone_box(&self) -> Box<dyn FileSystem> {
        Box::new(Empty)
    }
    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}

async fn parse(source: &str) -> Result<(Chart, Vec<usize>)> {
    let extra = ChartExtra::default();
    if !source.trim_start().starts_with('{') {
        return Ok((parse_pec(source, extra)?, vec![]));
    }
    let mut obj: serde_json::Value = serde_json::from_str(source)?;
    if obj.get("formatVersion").is_some() {
        return Ok((parse_phigros(source, extra)?, vec![]));
    }
    let lines = obj["judgeLineList"]
        .as_array_mut()
        .context("judgeLineList")?;
    ensure!(lines.len() <= 4096, "too many lines");
    let mut custom = vec![];
    for (id, line) in lines.iter_mut().enumerate() {
        if line["Texture"] != "line.png" {
            custom.push(id);
        }
        line["Texture"] = "line.png".into();
        // Keep the geometry, not the custom graphics or samples.
        if let Some(notes) = line["notes"].as_array_mut() {
            for note in notes {
                if let Some(map) = note.as_object_mut() {
                    map.remove("hitsound");
                    map.remove("hitSound");
                }
            }
        }
    }
    let modern = env::args().nth(1).as_deref() == Some("modern");
    Ok((
        parse_rpe(&serde_json::to_string(&obj)?, &mut Empty, extra, modern).await?,
        custom,
    ))
}

fn pose(
    lines: &mut [JudgeLine],
    id: usize,
    t: f64,
    depth: usize,
    aspect: f32,
) -> Result<(Vector, f32)> {
    ensure!(depth <= 64 && id < lines.len(), "invalid line ancestry");
    let line = &mut lines[id];
    line.object.set_time(t);
    let mut p = line.object.translation.now();
    p.y /= aspect;
    let mut r = line.object.rotation.now().to_radians();
    let rotate = line.rot_with_parent;
    if let Some(parent) = line.parent {
        let (q, angle) = pose(lines, parent, t, depth + 1, aspect)?;
        let (s, c) = angle.sin_cos();
        p = q + Vector::new(c * p.x - s * p.y, s * p.x + c * p.y);
        if rotate {
            r += angle;
        }
    }
    Ok((p, r))
}

fn screen(p: Vector, aspect: f32) -> (f32, f32) {
    (0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y * aspect)
}

fn export(mut chart: Chart, custom: &[usize], aspect: f32, mut out: impl Write) -> Result<()> {
    let mut count = 0;
    let mut uid = 0;
    let mut final_frame = 0;
    for id in 0..chart.lines.len() {
        let mut notes = std::mem::take(&mut chart.lines[id].notes);
        notes.sort_unstable_by(|a, b| a.time.total_cmp(&b.time));
        for mut note in notes {
            let (kind, end, tail) = match note.kind {
                NoteKind::Click => (0., note.time, note.height),
                NoteKind::Hold {
                    end_time,
                    end_height,
                } => (1., end_time.max(note.time), end_height),
                NoteKind::Flick => (2., note.time, note.height),
                NoteKind::Drag => (3., note.time, note.height),
            };
            if !(0.0..=1200.).contains(&note.time) || end > note.time + 60. || !end.is_finite() {
                continue;
            }
            let (q, rot) = pose(&mut chart.lines, id, note.time, 0, aspect)?;
            note.object.set_time(note.time);
            let hit = screen(
                q + Vector::new(rot.cos(), rot.sin()) * note.object.translation.0.now(),
                aspect,
            );
            let sign = if note.above { 1.0 } else { -1.0 };
            let start_frame = ((note.time - 0.95) * FPS).ceil() as i32;
            let last_frame = ((end + 0.16) * FPS).floor() as i32;
            final_frame = final_frame.max(last_frame);
            for frame in start_frame..=last_frame {
                let t = frame as f64 / FPS;
                let (center, theta) = pose(&mut chart.lines, id, t, 0, aspect)?;
                let line = &mut chart.lines[id];
                line.height.set_time(t);
                line.incline.set_time(t);
                let h = line.height.now() as f64;
                note.object.set_time(t);
                let tr = note.object.translation.now();
                let ctrl = line.ctrl_obj.get_mut();
                ctrl.set_height((note.height - h + tr.y as f64 / note.speed.max(1e-6)) * 450.);
                let speed = note.speed * ctrl.y.now_opt().unwrap_or(1.) as f64;
                let delta = (note.height - h) * speed;
                let offset = if kind == 1. && t >= note.time {
                    0.
                } else {
                    delta as f32
                };
                let incline = line.incline.now().to_radians().sin();
                let xfactor = if kind == 1. {
                    1.
                } else {
                    (1. - incline * (offset + tr.y) * 1.25) * ctrl.pos.now_opt().unwrap_or(1.)
                };
                let (s, c) = theta.sin_cos();
                let along = Vector::new(c, s);
                let normal = Vector::new(-s, c) * sign;
                let (x, y) = screen(
                    center + along * (tr.x * xfactor) + normal * ((offset + tr.y) / aspect),
                    aspect,
                );
                let (tx, ty) = screen(center + along * tr.x, aspect);
                let length = ((tail - h) * speed - offset as f64) as f32 * 0.5 / aspect;
                let scale =
                    note.object.scale.0.now_opt().unwrap_or(1.) * ctrl.size.now_opt().unwrap_or(1.);
                let hidden = (!line.show_below && t < note.time && delta < -0.001)
                    || line.object.alpha.now() < 0.;
                let alpha = if hidden {
                    0.
                } else {
                    note.object.now_alpha() * ctrl.alpha.now_opt().unwrap_or(1.)
                };
                let angle = -theta + if note.above { 0. } else { std::f32::consts::PI };
                let row: [f32; 20] = [
                    frame as f32,
                    uid as f32,
                    (note.time - t) as f32,
                    (end - t) as f32,
                    kind,
                    x,
                    y,
                    angle,
                    tx,
                    ty,
                    length,
                    scale,
                    alpha,
                    line.object.now_alpha(),
                    note.multiple_hint as u8 as f32,
                    note.fake as u8 as f32,
                    id as f32,
                    hit.0,
                    hit.1,
                    chart.offset,
                ];
                if row.iter().all(|v| v.is_finite()) {
                    for v in row {
                        out.write_all(&v.to_le_bytes())?;
                    }
                    count += 1;
                    ensure!(count <= MAX_RECORDS, "too many motion samples");
                }
            }
            uid += 1;
        }
    }
    ensure!(count > 0, "empty chart");
    // Decorative lines can be separate from the invisible line carrying the notes.
    let mut line_count = vec![0u8; final_frame as usize + 1];
    let length_factor = if chart.settings.line_reference_y_axis {
        1. / aspect
    } else {
        1.
    };
    for id in 0..chart.lines.len() {
        let line = &chart.lines[id];
        if custom.contains(&id)
            || line.attach_ui.is_some()
            || !matches!(line.kind, prpr::core::JudgeLineKind::Normal)
        {
            continue;
        }
        for (frame, density) in line_count.iter_mut().enumerate() {
            if *density >= 16 {
                continue;
            }
            let t = frame as f64 / FPS;
            chart.lines[id].object.alpha.set_time(t);
            let a = chart.lines[id].object.now_alpha().min(1.);
            if a < 0.07 {
                continue;
            }
            let (p, angle) = pose(&mut chart.lines, id, t, 0, aspect)?;
            let (x, y) = screen(p, aspect);
            let (s, c) = angle.sin_cos();
            let scale = chart.lines[id].object.scale.now_with_def(1., 1.);
            let half = 3. * chart.settings.line_length_scale * scale.x.abs() * length_factor;
            let d = (p.x * s - p.y * c).abs();
            if d > s.abs() + c.abs() / aspect + 0.1 || half < 0.01 || scale.y.abs() < 0.03 {
                continue;
            }
            let row: [f32; 20] = [
                frame as f32,
                -1.,
                0.,
                0.,
                -1.,
                x,
                y,
                -angle,
                0.,
                0.,
                half,
                scale.y.abs(),
                a,
                a,
                0.,
                0.,
                id as f32,
                0.,
                0.,
                chart.offset,
            ];
            if row.iter().all(|v| v.is_finite()) {
                for v in row {
                    out.write_all(&v.to_le_bytes())?;
                }
                *density += 1;
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take(80 << 20).read_to_end(&mut bytes)?;
    let s = String::from_utf8_lossy(&bytes);
    let rt = tokio::runtime::Builder::new_current_thread().build()?;
    let (chart, custom) = rt.block_on(parse(s.trim_start_matches('\u{feff}')))?;
    let aspect = env::args()
        .nth(2)
        .map(|s| s.parse::<f32>())
        .transpose()?
        .unwrap_or(DEFAULT_ASPECT);
    ensure!((0.65..=2.5).contains(&aspect), "invalid playfield aspect");
    export(
        chart,
        &custom,
        aspect,
        io::BufWriter::new(io::stdout().lock()),
    )
}

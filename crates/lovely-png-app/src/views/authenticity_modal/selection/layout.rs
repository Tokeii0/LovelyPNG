//! Locate rectangular, textured islands on a relatively flat UI background.
//! This only proposes editable crops. It never identifies an app or changes a verdict.
use super::{Rect, RgbaImageBuffer};

const STEP: usize = 8;

fn rgb(buf: &RgbaImageBuffer, x: usize, y: usize) -> [u8; 3] {
    let i = (y * buf.width as usize + x) * 4;
    if buf.pixels[i + 3] == 0 {
        return [0; 3];
    }
    [buf.pixels[i], buf.pixels[i + 1], buf.pixels[i + 2]]
}

// Find a long image/UI boundary close to the coarse grid edge. Ignore short
// edges inside the image, for instance a line of overlaid text.
fn refine(buf: &RgbaImageBuffer, horizontal: bool, edge: usize, from: usize, to: usize) -> usize {
    let limit = if horizontal { buf.height } else { buf.width } as usize;
    let sample = |p, t| {
        if horizontal {
            rgb(buf, t, p)
        } else {
            rgb(buf, p, t)
        }
    };
    // The density pass omits one tile around the perimeter. If there is no
    // image/UI transition here, extend edge-to-edge photos to the frame.
    let mut best = if edge == STEP {
        0
    } else if edge == (limit / STEP - 1) * STEP {
        limit
    } else {
        edge
    };
    let mut best_score = (to - from) / 2;
    for p in edge.saturating_sub(STEP * 2).max(1)..=(edge + STEP * 2).min(limit - 1) {
        let count = (from..to)
            .filter(|&t| {
                sample(p, t)
                    .into_iter()
                    .zip(sample(p - 1, t))
                    .any(|(a, b)| a.abs_diff(b) > 24)
            })
            .count();
        let score = count.saturating_sub(p.abs_diff(edge) * (to - from) / (STEP * 4));
        if score > best_score {
            best = p;
            best_score = score;
        }
    }
    best
}

pub(super) fn proposals(buf: &RgbaImageBuffer, hint: bool) -> Vec<Rect> {
    let (w, h) = (buf.width as usize, buf.height as usize);
    if w < 48 || h < 48 {
        return vec![];
    }
    let (cols, rows) = (w / STEP, h / STEP);
    let mut textured = vec![false; rows * cols];
    let mut flat = 0;
    let mut counts = vec![0u8; 1 << 15];
    for (i, flag) in textured.iter_mut().enumerate() {
        let (x, y) = (i % cols * STEP, i / cols * STEP);
        let mut keys = [0usize; STEP * STEP];
        let mut unique = 0;
        let mut peak = 0;
        for (j, key) in keys.iter_mut().enumerate() {
            *key = rgb(buf, x + j % STEP, y + j / STEP)
                .into_iter()
                .fold(0, |n, v| (n << 5) | usize::from(v >> 3));
            let bin = &mut counts[*key];
            unique += usize::from(*bin == 0);
            *bin += 1;
            peak = peak.max(*bin);
        }
        for key in keys {
            counts[key] = 0;
        }
        flat += usize::from(peak >= 60);
        *flag = unique >= 5 && peak <= 42;
    }
    if flat * (if hint { 14 } else { 5 }) < textured.len() {
        return vec![];
    }
    // Suppress isolated icons, antialiased text rows and thin borders.
    let mut dense = vec![false; textured.len()];
    for y in 1..rows - 1 {
        for x in 1..cols - 1 {
            let n = (y - 1..=y + 1)
                .map(|r| {
                    textured[r * cols + x - 1..=r * cols + x + 1]
                        .iter()
                        .filter(|&&v| v)
                        .count()
                })
                .sum::<usize>();
            dense[y * cols + x] = n >= 5;
        }
    }
    let mut found = Vec::new();
    for start in 0..dense.len() {
        if !dense[start] {
            continue;
        }
        let mut stack = vec![start];
        dense[start] = false;
        let (mut l, mut t, mut r, mut b, mut area) = (cols, rows, 0, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % cols, i / cols);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
            area += 1;
            // Border cells in dense are always false.
            for j in [i - 1, i + 1, i - cols, i + cols] {
                if dense[j] {
                    dense[j] = false;
                    stack.push(j);
                }
            }
        }
        let (dx, dy) = (r - l, b - t);
        if dx < 5
            || dy < 5
            || area * 2 < dx * dy
            || dx.max(dy) > 5 * dx.min(dy)
            || area * 100 < rows * cols
        {
            continue;
        }
        let (l, t, r, b) = (l * STEP, t * STEP, r * STEP, b * STEP);
        let rect = Rect {
            x0: refine(buf, false, l, t, b) as u32,
            x1: refine(buf, false, r, t, b) as u32,
            y0: refine(buf, true, t, l, r) as u32,
            y1: refine(buf, true, b, l, r) as u32,
        };
        if rect.width() >= 32
            && rect.height() >= 32
            && rect.width() * rect.height() < buf.width * buf.height * 9 / 10
        {
            found.push(rect);
        }
    }
    found.sort_by_key(|r| std::cmp::Reverse(r.width() * r.height()));
    found.truncate(3);
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    fn texture(image: &mut RgbaImageBuffer, x0: u32, y0: u32, x1: u32, y1: u32) {
        for y in y0..y1 {
            for x in x0..x1 {
                let c = ((x * 17 + y * 3) % 140 + 60) as u8;
                image.set_pixel(x, y, [c, c / 2, c / 3, 255]);
            }
        }
    }
    #[test]
    fn screenshot_card_separates_text_and_icons() {
        let mut image = RgbaImageBuffer::new_transparent(360, 640);
        for y in (42..580).step_by(71) {
            for x in 70..250 {
                image.set_pixel(x, y, [230, 230, 230, 255]);
            }
        }
        texture(&mut image, 13, 26, 45, 58);
        assert!(proposals(&image, true).is_empty());
        texture(&mut image, 70, 94, 296, 301);
        texture(&mut image, 128, 430, 280, 571);
        let boxes = proposals(&image, true);
        assert_eq!(boxes.len(), 2);
        assert_eq!(
            boxes[0],
            Rect {
                x0: 70,
                y0: 94,
                x1: 296,
                y1: 301
            }
        );
        assert_eq!(
            boxes[1],
            Rect {
                x0: 128,
                y0: 430,
                x1: 280,
                y1: 571
            }
        );
    }
    #[test]
    fn recognizes_photo_with_a_single_tile_margin_without_metadata() {
        let mut image = RgbaImageBuffer::new_transparent(320, 240);
        texture(&mut image, 8, 40, 312, 200);
        assert_eq!(
            proposals(&image, false),
            vec![Rect::between((8, 40), (312, 200))]
        );
        texture(&mut image, 0, 40, 320, 200);
        assert_eq!(
            proposals(&image, true),
            vec![Rect::between((0, 40), (320, 200))]
        );
    }
    #[test]
    fn no_false_proposal_for_edge_to_edge_photo_or_tiny_input() {
        let mut image = RgbaImageBuffer::new_transparent(320, 240);
        texture(&mut image, 0, 0, 320, 240);
        assert!(proposals(&image, true).is_empty());
        assert!(proposals(&RgbaImageBuffer::new_transparent(1, 4), false).is_empty());
    }
}

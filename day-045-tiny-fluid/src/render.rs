//! Colour maps, field images and simple SVG line plots.

use crate::field::Field;

/// A perceptually ordered map (control points sampled from matplotlib's viridis).
pub fn viridis(t: f64) -> [u8; 3] {
    const P: [[f64; 3]; 9] = [
        [68.0, 1.0, 84.0],
        [71.0, 44.0, 122.0],
        [59.0, 81.0, 139.0],
        [44.0, 113.0, 142.0],
        [33.0, 144.0, 141.0],
        [39.0, 173.0, 129.0],
        [92.0, 200.0, 99.0],
        [170.0, 220.0, 50.0],
        [253.0, 231.0, 37.0],
    ];
    ramp(&P, t)
}

/// Blue, white, red for signed fields such as vorticity.
pub fn diverging(t: f64) -> [u8; 3] {
    const P: [[f64; 3]; 5] = [[33.0, 102.0, 172.0], [146.0, 197.0, 222.0], [247.0, 247.0, 247.0], [244.0, 165.0, 130.0], [178.0, 24.0, 43.0]];
    ramp(&P, t)
}

fn ramp(p: &[[f64; 3]], t: f64) -> [u8; 3] {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let x = t * (p.len() - 1) as f64;
    let k = (x.floor() as usize).min(p.len() - 2);
    let f = x - k as f64;
    let mut o = [0u8; 3];
    for c in 0..3 {
        o[c] = (p[k][c] * (1.0 - f) + p[k + 1][c] * f).round() as u8;
    }
    o
}

pub struct Image {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    pub fn new(w: usize, h: usize) -> Image {
        Image { w, h, rgb: vec![255; w * h * 3] }
    }
    pub fn put(&mut self, x: usize, y: usize, c: [u8; 3]) {
        if x < self.w && y < self.h {
            let k = 3 * (y * self.w + x);
            self.rgb[k..k + 3].copy_from_slice(&c);
        }
    }
    pub fn png(&self) -> Vec<u8> {
        crate::png::encode_rgb(self.w, self.h, &self.rgb)
    }
}

/// Paint a field (row 0 at the bottom) scaled up by `scale`, bilinearly sampled.
/// `map` turns a value into a colour; `mask` marks pixels to paint grey.
pub fn field_image(f: &Field, scale: usize, map: &dyn Fn(f64) -> [u8; 3], mask: Option<&dyn Fn(f64, f64) -> bool>) -> Image {
    let (w, h) = (f.nx * scale, f.ny * scale);
    let mut img = Image::new(w, h);
    for py in 0..h {
        for px in 0..w {
            let x = (px as f64 + 0.5) / scale as f64 - 0.5;
            let y = ((h - 1 - py) as f64 + 0.5) / scale as f64 - 0.5;
            let c = match mask {
                Some(m) if m(x + 0.5, y + 0.5) => [90, 90, 90],
                _ => map(f.sample(x, y)),
            };
            img.put(px, py, c);
        }
    }
    img
}

/// Draw dark contour lines of `f` at the given sorted levels over an image of the
/// same size and orientation as `field_image` makes.
pub fn contours(img: &mut Image, f: &Field, scale: usize, levels: &[f64]) {
    let (w, h) = (img.w, img.h);
    let band = |px: usize, py: usize| -> usize {
        let x = (px as f64 + 0.5) / scale as f64 - 0.5;
        let y = ((h - 1 - py) as f64 + 0.5) / scale as f64 - 0.5;
        let v = f.sample(x, y);
        levels.partition_point(|&l| l < v)
    };
    let mut bands = vec![0usize; w * h];
    for py in 0..h {
        for px in 0..w {
            bands[py * w + px] = band(px, py);
        }
    }
    for py in 0..h {
        for px in 0..w {
            let b = bands[py * w + px];
            let edge = (px + 1 < w && bands[py * w + px + 1] != b) || (py + 1 < h && bands[(py + 1) * w + px] != b);
            if edge {
                img.put(px, py, [20, 20, 20]);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Series {
    pub name: String,
    pub points: Vec<(f64, f64)>,
    pub color: &'static str,
    /// draw markers instead of a line
    pub markers: bool,
}

/// A minimal SVG line plot with axes, ticks and a legend.
pub fn svg_plot(title: &str, xlabel: &str, ylabel: &str, series: &[Series], logx: bool, logy: bool) -> String {
    let (w, h) = (640.0, 420.0);
    let (l, r, t, b) = (70.0, 20.0, 40.0, 55.0);
    let tx = |v: f64| if logx { v.log10() } else { v };
    let ty = |v: f64| if logy { v.log10() } else { v };
    let all: Vec<(f64, f64)> = series.iter().flat_map(|s| s.points.iter().map(|&(x, y)| (tx(x), ty(y)))).filter(|p| p.0.is_finite() && p.1.is_finite()).collect();
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in &all {
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    if !x0.is_finite() {
        (x0, x1, y0, y1) = (0.0, 1.0, 0.0, 1.0);
    }
    if x1 - x0 < 1e-12 {
        x1 = x0 + 1.0;
    }
    if y1 - y0 < 1e-12 {
        y1 = y0 + 1.0;
    }
    let pad = 0.05 * (y1 - y0);
    let (y0, y1) = (y0 - pad, y1 + pad);
    let sx = |x: f64| l + (x - x0) / (x1 - x0) * (w - l - r);
    let sy = |y: f64| h - b - (y - y0) / (y1 - y0) * (h - t - b);
    let mut s = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n");
    s += &format!("<text x=\"{}\" y=\"22\" text-anchor=\"middle\" font-size=\"15\">{}</text>\n", w / 2.0, esc(title));
    s += &format!("<rect x=\"{l}\" y=\"{t}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"#333\"/>\n", w - l - r, h - t - b);
    for k in 0..=5 {
        let xv = x0 + (x1 - x0) * k as f64 / 5.0;
        let yv = y0 + (y1 - y0) * k as f64 / 5.0;
        let xs = if logx { fmt(10f64.powf(xv)) } else { fmt(xv) };
        let ys = if logy { fmt(10f64.powf(yv)) } else { fmt(yv) };
        s += &format!("<line x1=\"{0:.1}\" y1=\"{1}\" x2=\"{0:.1}\" y2=\"{2}\" stroke=\"#ddd\"/><text x=\"{0:.1}\" y=\"{3}\" text-anchor=\"middle\">{4}</text>\n", sx(xv), t, h - b, h - b + 16.0, xs);
        s += &format!("<line x1=\"{1}\" y1=\"{0:.1}\" x2=\"{2}\" y2=\"{0:.1}\" stroke=\"#ddd\"/><text x=\"{3}\" y=\"{4:.1}\" text-anchor=\"end\">{5}</text>\n", sy(yv), l, w - r, l - 6.0, sy(yv) + 4.0, ys);
    }
    s += &format!("<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>\n", (l + w - r) / 2.0, h - 12.0, esc(xlabel));
    s += &format!("<text x=\"16\" y=\"{}\" text-anchor=\"middle\" transform=\"rotate(-90 16 {})\">{}</text>\n", (t + h - b) / 2.0, (t + h - b) / 2.0, esc(ylabel));
    for (k, se) in series.iter().enumerate() {
        let pts: Vec<(f64, f64)> = se.points.iter().map(|&(x, y)| (tx(x), ty(y))).filter(|p| p.0.is_finite() && p.1.is_finite()).collect();
        if se.markers {
            for &(x, y) in &pts {
                s += &format!("<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.5\"/>\n", sx(x), sy(y), se.color);
            }
        } else if !pts.is_empty() {
            let d: Vec<String> = pts.iter().map(|&(x, y)| format!("{:.1},{:.1}", sx(x), sy(y))).collect();
            s += &format!("<polyline points=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.6\"/>\n", d.join(" "), se.color);
        }
        let ly = t + 16.0 + 16.0 * k as f64;
        s += &format!("<rect x=\"{}\" y=\"{}\" width=\"12\" height=\"3\" fill=\"{}\"/><text x=\"{}\" y=\"{}\">{}</text>\n", l + 10.0, ly - 4.0, se.color, l + 28.0, ly, esc(&se.name));
    }
    s += "</svg>\n";
    s
}

fn fmt(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e4 || v.abs() < 1e-3 {
        format!("{:.1e}", v)
    } else {
        let s = format!("{:.3}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_maps() {
        assert_eq!(viridis(0.0), [68, 1, 84]);
        assert_eq!(viridis(1.0), [253, 231, 37]);
        assert_eq!(viridis(f64::NAN), [68, 1, 84]);
        assert_eq!(diverging(0.5), [247, 247, 247]);
        assert_eq!(diverging(2.0), [178, 24, 43]);
    }

    #[test]
    fn images_and_contours() {
        let f = Field::from_fn(8, 4, |i, _| i as f64);
        let mask = |x: f64, _y: f64| x < 1.0;
        let mut img = field_image(&f, 2, &|v| viridis(v / 7.0), Some(&mask));
        assert_eq!((img.w, img.h), (16, 8));
        assert_eq!(&img.rgb[0..3], &[90, 90, 90]);
        contours(&mut img, &f, 2, &[3.0, 5.0]);
        assert!(img.rgb.chunks(3).any(|c| c == [20, 20, 20]));
        let p = img.png();
        assert_eq!(&p[1..4], b"PNG");
        img.put(100, 100, [0, 0, 0]);
    }

    #[test]
    fn plot() {
        let s = vec![
            Series { name: "a<b".into(), points: vec![(1.0, 1.0), (10.0, 0.01)], color: "#c00", markers: false },
            Series { name: "m".into(), points: vec![(2.0, 0.1)], color: "#00c", markers: true },
        ];
        let svg = svg_plot("t", "x", "y", &s, true, true);
        assert!(svg.starts_with("<svg") && svg.contains("a&lt;b") && svg.contains("circle"));
        let svg = svg_plot("flat", "x", "y", &[Series { name: "z".into(), points: vec![(1.0, 2.0)], color: "#000", markers: false }], false, false);
        assert!(svg.contains("polyline"));
        let empty = svg_plot("e", "x", "y", &[], false, false);
        assert!(empty.ends_with("</svg>\n"));
        assert_eq!(fmt(0.0), "0");
        assert_eq!(fmt(123456.0), "1.2e5");
        assert_eq!(fmt(0.5), "0.5");
    }
}

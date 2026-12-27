/// Clean one low-resolution mask using the eight-connected regions of each sign.
pub(super) fn clean(mask: &mut [f32], side: usize, max_area: usize) {
    if max_area == 0 {
        return;
    }
    let mut visited = vec![false; mask.len()];
    let mut component = Vec::new();
    replace_small_regions(
        mask,
        side,
        false,
        max_area,
        0.1,
        &mut visited,
        &mut component,
    );

    let foreground = mask.iter().filter(|&&value| value > 0.).count();
    let max_sprinkle = max_area.min(foreground / 2);
    if max_sprinkle != 0 {
        visited.fill(false);
        replace_small_regions(
            mask,
            side,
            true,
            max_sprinkle,
            -0.1,
            &mut visited,
            &mut component,
        );
    }
}

fn replace_small_regions(
    mask: &mut [f32],
    side: usize,
    foreground: bool,
    max_area: usize,
    replacement: f32,
    visited: &mut [bool],
    component: &mut Vec<usize>,
) {
    for start in 0..mask.len() {
        if visited[start] || (mask[start] > 0.) != foreground {
            continue;
        }
        component.clear();
        component.push(start);
        visited[start] = true;
        let mut cursor = 0;
        while cursor < component.len() {
            let pixel = component[cursor];
            cursor += 1;
            let (y, x) = (pixel / side, pixel % side);
            for row in y.saturating_sub(1)..=(y + 1).min(side - 1) {
                for col in x.saturating_sub(1)..=(x + 1).min(side - 1) {
                    let index = row * side + col;
                    if !visited[index] && (mask[index] > 0.) == foreground {
                        visited[index] = true;
                        component.push(index);
                    }
                }
            }
        }
        if component.len() <= max_area {
            for &index in component.iter() {
                mask[index] = replacement;
            }
        }
    }
}

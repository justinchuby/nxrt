//! Reference vectors shared by decoder goldens and operator replay.
use half::f16;
pub fn write_reference_half(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
}

pub fn reference_payload(name: &str, size: usize) -> Vec<u8> {
    let mut bytes: Vec<_> = (0..size)
        .map(|index| (index as u8).wrapping_mul(37).wrapping_add(11))
        .collect();
    match name {
        "gguf:q4_0" | "gguf:q5_0" | "gguf:q8_0" | "gguf:iq2_xxs" | "gguf:iq2_xs"
        | "gguf:iq3_xxs" | "gguf:iq1_s" | "gguf:iq4_nl" | "gguf:iq3_s" | "gguf:iq2_s"
        | "gguf:q1_0" | "gguf:q2_0" => write_reference_half(&mut bytes, 0, 0.75),
        "gguf:q4_1" | "gguf:q5_1" | "gguf:q8_1" => {
            write_reference_half(&mut bytes, 0, 0.75);
            write_reference_half(&mut bytes, 2, -0.5);
        }
        "gguf:q2_k" => {
            write_reference_half(&mut bytes, 80, 0.75);
            write_reference_half(&mut bytes, 82, 0.25);
        }
        "gguf:q3_k" => write_reference_half(&mut bytes, 108, 0.75),
        "gguf:q4_k" | "gguf:q5_k" => {
            write_reference_half(&mut bytes, 0, 0.75);
            write_reference_half(&mut bytes, 2, 0.25);
        }
        "gguf:q6_k" => write_reference_half(&mut bytes, 208, 0.75),
        "gguf:q8_k" => bytes[..4].copy_from_slice(&0.75f32.to_le_bytes()),
        "gguf:iq4_xs" => write_reference_half(&mut bytes, 0, 0.75),
        "gguf:iq1_m" => {
            let bits = f16::from_f32(0.75).to_bits();
            for index in 0..4 {
                let offset = 48 + 2 * index;
                let low = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) & 0x0fff;
                let word = low | (((bits >> (4 * index)) & 15) << 12);
                bytes[offset..offset + 2].copy_from_slice(&word.to_le_bytes());
            }
        }
        "gguf:tq1_0" => write_reference_half(&mut bytes, 52, 0.75),
        "gguf:tq2_0" => write_reference_half(&mut bytes, 64, 0.75),
        "gguf:f8_e4m3" => bytes[0] = 0xb8,
        "gguf:mxfp4" => bytes[0] = 126,
        "gguf:nvfp4" => bytes[..4].copy_from_slice(&[0x38, 0x21, 0x01, 0x7f]),
        _ => panic!("missing reference payload for {name}"),
    }
    bytes
}

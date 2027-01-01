//! Exact-path static hosting of the pinned upstream Llama Chat build.
//! No filesystem access or network download occurs when a server starts.
use axum::{
    http::{HeaderMap, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
include!(concat!(env!("OUT_DIR"), "/llama_chat_assets.rs"));

fn asset_path(path: &str) -> &str {
    let path = path.strip_prefix('/').unwrap_or(path);
    if path.is_empty() { "index.html" } else { path }
}
pub(crate) fn is_asset(path: &str) -> bool {
    asset(asset_path(path)).is_some()
}

// Explicit weights override the wildcard. Absent Accept-Encoding keeps the
// identity response for API clients that do not transparently decode gzip.
fn use_gzip(headers: &HeaderMap) -> Option<bool> {
    let mut gzip = None;
    let mut identity = None;
    let mut wildcard = None;
    for value in headers.get_all(header::ACCEPT_ENCODING) {
        for item in value.to_str().unwrap_or_default().split(',') {
            let (coding, weight) = item.split_once(';').map_or((item, 1.), |(name, param)| {
                let weight = param
                    .split_once('=')
                    .filter(|(key, _)| key.trim().eq_ignore_ascii_case("q"))
                    .and_then(|(_, q)| q.trim().parse::<f32>().ok())
                    .filter(|q| (0.0..=1.0).contains(q))
                    .unwrap_or(0.);
                (name, weight)
            });
            match coding.trim().to_ascii_lowercase().as_str() {
                "gzip" | "x-gzip" => gzip = Some(weight),
                "identity" => identity = Some(weight),
                "*" => wildcard = Some(weight),
                _ => (),
            }
        }
    }
    let gzip = gzip.or(wildcard).unwrap_or(0.);
    if gzip > 0. && gzip >= identity.unwrap_or(0.) {
        Some(true)
    } else if identity.or(wildcard) == Some(0.) {
        None
    } else {
        Some(false)
    }
}

pub(crate) async fn serve(uri: Uri, headers: HeaderMap) -> Response {
    use axum::body::Body;
    use std::io::Read;
    let path = asset_path(uri.path());
    let Some(body) = asset(path) else {
        return crate::routes::ApiError::not_found(format!(
            "path '{}' is not served; open / for Llama Chat or /v1/models for model discovery",
            uri.path()
        ))
        .into_response();
    };
    let content_type = match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "webmanifest" => "application/manifest+json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    };
    let cache = if path.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    let Some(compressed) = use_gzip(&headers) else {
        return (
            StatusCode::NOT_ACCEPTABLE,
            [(header::VARY, "Accept-Encoding")],
        )
            .into_response();
    };
    let body = if compressed {
        Body::from(body)
    } else {
        let mut data = Vec::new();
        if let Err(error) = flate2::read::GzDecoder::new(body).read_to_end(&mut data) {
            return crate::routes::ApiError::internal(format!(
                "Unable to decompress embedded asset {path}: {error}. Rebuild the server with intact UI resources."
            )).into_response();
        }
        Body::from(data)
    };
    let mut response = (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, cache),
            (header::VARY, "Accept-Encoding"),
        ],
        body,
    )
        .into_response();
    if compressed {
        response.headers_mut().insert(
            header::CONTENT_ENCODING,
            header::HeaderValue::from_static("gzip"),
        );
    }
    if path == "index.html" {
        response
            .headers_mut()
            .insert("cross-origin-opener-policy", "same-origin".parse().unwrap());
        response.headers_mut().insert(
            "cross-origin-embedder-policy",
            "require-corp".parse().unwrap(),
        );
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use std::io::Read;

    #[tokio::test]
    async fn negotiates_one_embedded_representation() {
        let mut headers = HeaderMap::new();
        let original = include_bytes!("../../vendor/llama-chat/assets/index.html");
        for (encoding, compressed) in [
            ("", false),
            ("br, GZip", true),
            ("*;q=1, gzip;q=0", false),
            ("gzip;q=0.1, identity;q=0.8", false),
            ("gzip;q=0.8, identity;q=0", true),
            ("*", true),
        ] {
            headers.insert(header::ACCEPT_ENCODING, encoding.parse().unwrap());
            let response = serve("/".parse().unwrap(), headers.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::VARY], "Accept-Encoding");
            assert_eq!(
                response.headers().contains_key(header::CONTENT_ENCODING),
                compressed
            );
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            if compressed {
                let mut decoded = Vec::new();
                flate2::read::GzDecoder::new(&body[..])
                    .read_to_end(&mut decoded)
                    .unwrap();
                assert_eq!(decoded, original.as_slice());
            } else {
                assert_eq!(body.as_ref(), original);
            }
        }
        headers.insert(header::ACCEPT_ENCODING, "gzip;q=0".parse().unwrap());
        headers.append(header::ACCEPT_ENCODING, "identity;q=0".parse().unwrap());
        assert_eq!(
            serve("/".parse().unwrap(), headers).await.status(),
            StatusCode::NOT_ACCEPTABLE
        );
    }
}

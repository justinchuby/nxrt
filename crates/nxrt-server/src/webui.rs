//! Only compiled-in UI paths may bypass API authentication.
#[cfg(feature = "web-ui")]
mod assets;
#[cfg(feature = "web-ui")]
pub(crate) use assets::{is_asset, serve};

#[cfg(not(feature = "web-ui"))]
pub(crate) fn is_asset(_: &str) -> bool {
    false
}

#[cfg(not(feature = "web-ui"))]
pub(crate) async fn serve(uri: axum::http::Uri) -> impl axum::response::IntoResponse {
    crate::routes::ApiError::not_found(format!(
        "path '{}' is not served. Use /v1/models for model discovery or build with the web-ui feature for Llama Chat",
        uri.path()
    ))
}

#[cfg(all(test, not(feature = "web-ui")))]
mod tests {
    use super::*;
    use axum::response::IntoResponse;
    #[tokio::test]
    async fn api_only_has_no_public_assets() {
        for path in ["/", "/index.html", "/favicon.ico"] {
            assert!(!is_asset(path));
            let response = serve(path.parse().unwrap()).await.into_response();
            assert_eq!(response.status(), 404);
        }
    }
}

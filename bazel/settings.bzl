"""Build settings for Cargo feature selection and test compilation."""

def _setting_impl(_ctx):
    return []

# `--//bazel:features=<package>/<feature>`, repeatable. Enables Cargo targets
# whose `required-features` are off by default, as `cargo test --features`.
features_flag = rule(
    implementation = _setting_impl,
    build_setting = config.string(flag = True, allow_multiple = True),
)

bool_setting = rule(
    implementation = _setting_impl,
    build_setting = config.bool(flag = True),
)
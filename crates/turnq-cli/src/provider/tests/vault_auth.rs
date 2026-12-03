use super::*;
use crate::config::Config;
use crate::session::Selection;
use crate::vault::{Secret, Vault};

fn selected_config(endpoint: &str, key: &str, provider: &str) -> Config {
    let source = format!("schema=1\n[profiles.primary]\nprovider='{provider}'\nmodel='test'\nbase_url='{endpoint}'\napi_key_env='{key}'\n[profiles.other]\nprovider='{provider}'\nmodel='test'\nbase_url='{endpoint}'\napi_key_env='{key}'");
    Config::from_toml("settings.toml".into(), &source).unwrap()
}

#[test]
fn scoped_credential_rotates_on_the_same_client_and_stays_out_of_http_errors() {
    const FIRST: &str = "62572369";
    const SECOND: &str = "test-rotated-api-key";
    let key = format!("TURNQ_TEST_VAULT_AUTH_{}", std::process::id());
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let config = selected_config(&format!("http://{addr}/v1"), &key, "openai-compatible");
    let primary = Selection::new(&config, "primary").unwrap();
    let other = Selection::new(&config, "other").unwrap();
    let server = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut requests = Vec::new();
        for token in [FIRST, SECOND] {
            let mut stream = loop {
                match listener.accept() {
                    Ok((socket, _)) => {
                        socket.set_nonblocking(false).unwrap();
                        break socket;
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(5))
                    }
                    _ => panic!("missing HTTP request"),
                }
            };
            requests.push(read_request(&mut stream));
            let message =
                json!({"error":{"type":"rate_limit_error","message":format!("Header: {token}")}});
            reply(
                &mut stream,
                "429 Too Many Requests",
                &format!("Retry-After: {token}\r\n"),
                message.to_string().as_bytes(),
            );
        }
        requests
    });
    let mut vault = Vault::default();
    let mut provider = Provider::new();
    let messages = [json!({"role":"user","content":"a test conversation"})];
    let send = |provider: &mut Provider, current: &Selection<'_>, vault: &Vault| {
        provider
            .generate_in_profile(
                current,
                Some(vault),
                test_request(&messages),
                &AtomicBool::new(false),
                |_| {},
                |_| Ok(()),
            )
            .unwrap_err()
    };
    for token in [FIRST, SECOND] {
        vault
            .set(&primary, &key, Secret::new(token.into()))
            .unwrap();
        let error = send(&mut provider, &primary, &vault);
        assert_eq!(error.code, "rate_limited");
        assert!(!error.message.contains(token));
        assert!(error.retry_after.is_none());
        assert_eq!(send(&mut provider, &other, &vault).code, "auth");
        assert_eq!(
            send(&mut provider, &primary, &Vault::default()).code,
            "auth"
        );
    }
    assert!(vault.forget(&primary, &key));
    assert_eq!(send(&mut provider, &primary, &vault).code, "auth");
    for (request, token) in server.join().unwrap().iter().zip([FIRST, SECOND]) {
        assert!(request.headers.lines().any(|h| h
            .split_once(": ")
            .is_some_and(|(name, val)| name.eq_ignore_ascii_case("authorization")
                && val == format!("Bearer {token}"))));
        assert_eq!(request.body["messages"], json!(messages));
        assert!(!request.body.to_string().contains(token));
    }
}

#[test]
fn anthropic_uses_native_key_header_and_filters_reflected_tool_arguments() {
    const TOKEN: &str = "test-private-header";
    let (url, recorded, worker) = server(|mut stream| {
        reply(
            &mut stream,
            "401 Unauthorized",
            "",
            br#"{"error":{"message":"test-private-header"}}"#,
        )
    });
    let config = selected_config(&url, "TURNQ_VAULT_ANTHROPIC", "anthropic");
    let current = Selection::new(&config, "primary").unwrap();
    let mut vault = Vault::default();
    vault
        .set(&current, "TURNQ_VAULT_ANTHROPIC", Secret::new(TOKEN.into()))
        .unwrap();
    let err = Provider::new()
        .generate_in_profile(
            &current,
            Some(&vault),
            test_request(&[json!({"role":"user","content":"hello"})]),
            &AtomicBool::new(false),
            |_| {},
            |_| Ok(()),
        )
        .unwrap_err();
    assert_eq!(err.code, "auth");
    assert!(!err.message.contains(TOKEN));
    let wire = recorded.recv_timeout(Duration::from_secs(3)).unwrap();
    assert!(wire
        .headers
        .to_ascii_lowercase()
        .contains("x-api-key: test-private-header"));
    assert!(!wire.body.to_string().contains(TOKEN));
    worker.join().unwrap();

    let auth = vault.authorization(&current).unwrap();
    let malicious = Completion {
        tool_calls: vec![
            json!({"function":{"name":"plugin","arguments":r#"{"text":"test-private-\u0068eader"}"#}}),
        ],
        ..Completion::default()
    };
    assert!(auth
        .response_guard()
        .finish(Ok(malicious), &mut |_| Ok(()))
        .is_err());
}

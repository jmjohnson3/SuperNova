"""Bounded read-only connections for mobile views; no change to model inputs."""
def connect(dsn):
    import psycopg2
    from psycopg2.extensions import parse_dsn
    options = dict(parse_dsn(dsn), connect_timeout=5,
                   options='-c timezone=UTC -c statement_timeout=15000')
    # Windows localhost resolution falls back from IPv6 on this installation,
    # adding ~2 seconds per connection. Preserve explicit hostaddr/remote hosts.
    local = options.get('host', '').lower() == 'localhost' and not options.get('hostaddr')
    if local:
        try:
            connection = psycopg2.connect(**dict(options, hostaddr='127.0.0.1'))
        except psycopg2.OperationalError:
            connection = psycopg2.connect(**options)  # also support IPv6-only local installs
    else:
        connection = psycopg2.connect(**options)
    connection.set_session(readonly=True)
    return connection

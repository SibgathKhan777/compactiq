"""Test doubles that stand in for python-oracledb, so db.py's real code runs without a database."""


class FakeOraError:
    """What oracledb puts in DatabaseError.args[0]: an object with an ORA number."""
    def __init__(self, code, message=""):
        self.code = code
        self.full_code = f"ORA-{code:05d}"
        self.message = message or self.full_code


class FakeDatabaseError(Exception):
    def __init__(self, code, message=""):
        super().__init__(FakeOraError(code, message))


class FakeVar:
    def __init__(self):
        self.value = None

    def getvalue(self):
        return self.value


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.description = None
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def execute(self, sql, params=None):
        self.conn.calls.append(("execute", " ".join(sql.split()), params))
        for needle, rule in self.conn.rules:
            if needle in sql:
                if rule.get("raises"):
                    raise rule["raises"]
                self.description = rule.get("description")
                self._rows = list(rule.get("rows", []))
                return
        self.description, self._rows = None, []

    def executemany(self, sql, seq):
        self.conn.calls.append(("executemany", " ".join(sql.split()), list(seq)))

    def callproc(self, name, args):
        self.conn.calls.append(("callproc", name, list(args)))
        handler = self.conn.procs.get(name)
        if handler:
            handler(list(args))

    def var(self, _type):
        return FakeVar()

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConnection:
    def __init__(self):
        self.calls = []        # every execute / executemany / callproc, in order
        self.rules = []        # [(sql substring, {"rows": ..., "description": ..., "raises": ...})]
        self.procs = {}        # procedure name -> callable(args) that fills OUT parameters
        self.commits = 0
        self.rollbacks = 0

    def on(self, needle, rows=(), description=None, raises=None):
        self.rules.append((needle, {"rows": rows, "description": description, "raises": raises}))
        return self

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def statements(self, kind="execute"):
        return [c for c in self.calls if c[0] == kind]


class FakePool:
    def __init__(self, driver, kwargs):
        self.driver = driver
        self.kwargs = kwargs
        self.acquired = []
        self.released = []
        self.closed = False

    def acquire(self):
        if self.driver.fail_acquire:
            raise self.driver.fail_acquire
        conn = self.driver.new_connection()
        self.acquired.append(conn)
        return conn

    def release(self, conn):
        self.released.append(conn)

    def close(self, force=False):
        self.closed = True


class FakeDriver:
    """Quacks like the oracledb module for the few things db.py touches."""
    POOL_GETMODE_TIMEDWAIT = "TIMEDWAIT"
    DatabaseError = FakeDatabaseError

    def __init__(self):
        self.create_pool_calls = []
        self.pools = []
        self.fail_create = None
        self.fail_acquire = None
        self.connection_factory = FakeConnection
        self.connections = []

    def new_connection(self):
        conn = self.connection_factory()
        self.connections.append(conn)
        return conn

    def create_pool(self, **kwargs):
        self.create_pool_calls.append(kwargs)
        if self.fail_create:
            raise self.fail_create
        pool = FakePool(self, kwargs)
        self.pools.append(pool)
        return pool

    @property
    def last_connection(self):
        return self.connections[-1]

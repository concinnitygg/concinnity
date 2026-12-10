# concinnity-ffi

The C ABI a host application links to embed the Concinnity engine. The
generated header is `include/concinnity.h`.

The surface is one world's lifecycle inside a host-owned view: `cn_init`,
`cn_world_open`, `cn_world_step` (once per display refresh) and
`cn_world_close`.

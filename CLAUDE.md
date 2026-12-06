# CAR-Park (repositorio PÚBLICO)

Este directorio es un repositorio público de GitHub que acompaña al artículo. Las reglas del
proyecto están en `../CLAUDE.md`; aquí solo las propias del público:

- Todo en **inglés**: código, comentarios, docstrings, README, mensajes de commit.
- Nada privado: ni correos, ni temas de ntfy, ni usuarios/rutas del servidor, ni informes de
  revisión, ni el `.tex` del artículo, ni datos crudos (`*.sqlite`, `*.json.gz`).
- Git siempre con `git -C CAR-Park ...` desde la raíz privada. Antes de cada push: `/publicar`.
- La base de datos se lee de `$CARPARK_DATA` (por defecto `../data`); nunca rutas absolutas.
- `figures/` lo genera `make figuras`; no se edita a mano. `protocol/` y `live-hashes/` no se
  modifican una vez commiteados.

# Diagnóstico arquitectónico — Sesión 09 (pre-work)

Punto de partida: rama `session_08_minima` (commit `0f09618`). Corpus ingerido: 17 presupuestos,
60 chunks (ecommerce 5/20, finance 5/17, healthcare 4/13, industrial 3/10), todos con embedding.

---

## 1. Diagrama de la arquitectura actual

Hoy solo existe el servicio IA. El frontend y el backend de negocio **no existen** al cierre de la
Sesión 08: nadie consume `/search` salvo los scripts de consola.

```mermaid
flowchart TB
    subgraph FE["Frontend — no existe"]
        fe0["(ninguno)<br/>scripts de consola: query_examples.py, scripts/ingest_budgets.py"]
    end
    subgraph BE["Backend de negocio — no existe"]
        be0["(ninguno)"]
    end
    subgraph AI["Servicio IA — FastAPI (app/main.py), host :8010"]
        direction TB
        health["GET /health"]
        ingestAPI["POST /embeddings/ingest<br/>app/api/embeddings.py"]
        searchAPI["POST /search {query ≤ 2000 chars, k 1-50}<br/>app/api/search.py"]
        subgraph ING["Pipeline de ingesta"]
            chunker["chunker.py<br/>1 chunk por componente + cabecera de proyecto"]
            embedder["embedder.py<br/>text-embedding-3-small, 1536 dims, batch"]
            ingest["ingest.py<br/>documento + chunks en una transacción"]
        end
        retriever["retriever.py · semantic_search<br/>embebe la query tal cual"]
        store["store.py · nearest_chunks<br/>ORDER BY embedding &lt;=&gt; q LIMIT k<br/>sin umbral, sin filtros"]
    end
    pg[("Postgres 16 + pgvector :5434<br/>documents 1—N chunks<br/>embedding vector(1536), metadata JSONB + GIN")]
    openai(["OpenAI Embeddings API"])

    fe0 -.-> ingestAPI
    fe0 -.-> searchAPI
    ingestAPI --> chunker --> embedder --> ingest --> pg
    searchAPI --> retriever --> store --> pg
    embedder --> openai
    retriever --> openai
    searchAPI ==> fin["⛔ FIN DE LO IMPLEMENTADO<br/>lista cruda de chunks + distancias<br/>(sin estimación, sin consumidor)"]
```

Lo implementado **acaba** en la respuesta de `/search`: una lista ordenada de chunks con su
distancia coseno. No hay nada que convierta una transcripción en consulta ni esos chunks en una
estimación.

---

## 2. Trace anotado de `02_ambiguous.txt`

Script cliente: `scripts/trace_s09.py` (solo cliente, no modifica el servicio). Se ejecutó dentro
del contenedor `ai_service`, que ya tiene `OPENAI_API_KEY` en su entorno:

```bash
docker cp scripts/trace_s09.py <ai_service>:/tmp/s09/
docker cp examples/transcripts/02_ambiguous.txt <ai_service>:/tmp/s09/
docker exec -e AI_SERVICE_URL=http://localhost:8000 <ai_service> \
  python /tmp/s09/trace_s09.py /tmp/s09/02_ambiguous.txt
# desde el host, equivalente: AI_SERVICE_URL=http://localhost:8010 python scripts/trace_s09.py
```

### Paso 1 — Embeber la transcripción completa

El servicio no expone ningún endpoint que devuelva el vector, así que el script llama directamente a
OpenAI con el mismo modelo de la ingesta:

```bash
curl -s https://api.openai.com/v1/embeddings \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "text-embedding-3-small", "input": "<02_ambiguous.txt, 2854 chars>"}'
```

```
model=text-embedding-3-small dimension=1536 norm=1.000317
first=0.006279 last=0.019089
```

**Comentario:** un único vector de 1536 dimensiones, normalizado (norma ≈ 1), resume una reunión de
cinco minutos con al menos cinco necesidades distintas (tienda online, fidelización por puntos,
panel con stock, pago con tarjeta, emails de pedido) y mucho ruido conversacional (la tienda del
padre, el cuaderno, el primo de Francia). El vector es el promedio semántico de todo eso: no se
parece especialmente a ninguna de las necesidades.

### Paso 2 — Búsqueda semántica (top-5)

**2a. Transcripción completa → rechazada.**

```bash
curl -s -X POST localhost:8010/search -H "Content-Type: application/json" \
  -d '{"query": "<02_ambiguous.txt, 2854 chars>", "k": 5}'
```

```json
HTTP 422
{"detail": [{"type": "string_too_long", "loc": ["body", "query"],
  "msg": "String should have at most 2000 characters",
  "input": "Reunión exploratoria — sin título claro todavía\nCliente: Rubén Castaño ..."}]}
```

**Comentario:** el sistema actual no puede procesar la entrada real del producto. El límite de
2000 caracteres es razonable para una *query*, pero hoy no existe ninguna capa que convierta una
transcripción en una query. Además, el 422 devuelve el texto completo en `input`: en producción
eso reenvía datos del cliente en cada error.

**2b. Primeros 2000 caracteres (truncado a ciegas).**

```bash
curl -s -X POST localhost:8010/search -H "Content-Type: application/json" \
  -d '{"query": "<primeros 2000 chars de 02_ambiguous.txt>", "k": 5}'
```

Se pierde la cola a partir de `[00:03:40]`: mercados (España, quizá Francia), los emails de
confirmación de pedido y la petición explícita de presupuesto.

```json
HTTP 200
{
  "k": 5,
  "search_time_ms": 954,
  "results": [
    {"chunk_id": 17, "document_id": 5, "chunk_type": "budget_component", "distance": 0.5974451256231325,
     "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
     "metadata": {"budget_id": "BUD-2024-005", "component_id": "CART-002", "client_sector": "ecommerce", "main_technology": "node", "complexity": "high", "estimated_hours": 140, "year": 2024}},
    {"chunk_id": 16, "document_id": 5, "chunk_type": "budget_component", "distance": 0.6054177992569991,
     "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
     "metadata": {"budget_id": "BUD-2024-005", "component_id": "CATALOG-001", "client_sector": "ecommerce", "main_technology": "node", "complexity": "medium", "estimated_hours": 150, "year": 2024}},
    {"chunk_id": 19, "document_id": 5, "chunk_type": "budget_component", "distance": 0.6317181635793017,
     "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
     "metadata": {"budget_id": "BUD-2024-005", "component_id": "STORE-004", "client_sector": "ecommerce", "main_technology": "node", "complexity": "low", "estimated_hours": 60, "year": 2024}},
    {"chunk_id": 18, "document_id": 5, "chunk_type": "budget_component", "distance": 0.6318542585620885,
     "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
     "metadata": {"budget_id": "BUD-2024-005", "component_id": "RECO-003", "client_sector": "ecommerce", "main_technology": "node", "complexity": "medium", "estimated_hours": 110, "year": 2024}},
    {"chunk_id": 26, "document_id": 7, "chunk_type": "budget_component", "distance": 0.6400385822744694,
     "content": "[Project: Grocery delivery app with slot booking and route optimization]\n[Client sector: ecommerce | Year: 2024 | Main tech: go]\n\nComponent: Real-time inventory sync\nDescription: Near-real-time inventory synchronization from store systems with out-of-stock substitution suggestions.\nTech stack: go, kafka\nComplexity: medium\nEstimated hours: 120",
     "metadata": {"budget_id": "BUD-2024-007", "component_id": "INV-003", "client_sector": "ecommerce", "main_technology": "go", "complexity": "medium", "estimated_hours": 120, "year": 2024}}
  ]
}
```

**Comentario:** todas las distancias están entre 0.597 y 0.640, peores que las consultas de la
Sesión 08 (`output_examples.txt`, ≈ 0.41–0.60), y la diferencia entre el 1.º y el 5.º es de solo
0.043: el ranking es casi plano, el sistema no "está seguro" de nada. Aun así devuelve cinco
resultados con la misma autoridad, porque no hay umbral.

### Paso 3 — Lectura de los chunks devueltos

| # | Distancia | Presupuesto | Componente | Sector | ¿Relevante? |
|---|---|---|---|---|---|
| 1 | 0.5974 | BUD-2024-005 · Headless e-commerce + recomendaciones | Cart and checkout (140 h) | ecommerce | **Parcial.** Cubre el pago con tarjeta, pero con motor de promociones, impuestos y Redis: sobredimensionado para una tienda gourmet familiar. |
| 2 | 0.6054 | BUD-2024-005 | Product catalog API (150 h) | ecommerce | **Parcial.** Hace falta catálogo, pero no GraphQL + Elasticsearch + multidivisa. |
| 3 | 0.6317 | BUD-2024-005 | Storefront PWA (60 h) | ecommerce | **Sí, razonable.** Es la "tienda online" que pide Rubén. |
| 4 | 0.6319 | BUD-2024-005 | Personalized recommendations (110 h) | ecommerce | **No.** Rubén no pide recomendaciones; aparece porque arrastra el título del proyecto. |
| 5 | 0.6400 | BUD-2024-007 · Grocery delivery app | Real-time inventory sync (120 h) | ecommerce | **Dudoso.** Rubén quiere *ver* el stock en un panel, no sincronizar inventario en tiempo real con Kafka. |

Sí acierta el sector (ecommerce en los cinco). Lo que falla es todo lo demás:

- **4 de 5 chunks son del mismo presupuesto** (BUD-2024-005). En la práctica es un solo proyecto
  análogo, y es de escala empresarial.
- **El análogo más cercano por escala no entra.** BUD-2024-017, *"Bare-bones e-commerce MVP"*
  (160 h en total), tiene exactamente lo que pide Rubén: Checkout, Order email, Admin page, Cart y
  Product list. Con `k=50` sus chunks aparecen en las posiciones 6, 8, 9, 10, 19 y 21
  (0.641–0.693). Su "Order email" (MVP-005) queda en el puesto 21, en parte porque el truncado
  eliminó justo la frase de los correos.
- **Necesidades sin ningún chunk recuperado:** programa de puntos/fidelización (no existe en el
  corpus), panel de control con ventas y gráficas (existen *Merchant dashboard* en BUD-2024-003 y
  *Admin page* en BUD-2024-017, pero no aparecen) y emails de pedido.
- **Ningún chunk aporta el total del proyecto.** Cada chunk lleva sus horas de componente, pero no
  el `total_estimated_hours` del presupuesto, así que no se puede comparar el tamaño del proyecto.

Con este top-5, un generador estimaría una tienda headless con recomendaciones de unas 460 h,
cuando el análogo honesto es un MVP de unas 160 h más una pieza de fidelización sin referencia
histórica.

---

## 3. Diagnóstico: cinco fallos identificados

### Fallo 1 — No existe la conversión transcripción → consulta
- **Problema observado:** la transcripción completa (2854 chars) devuelve `HTTP 422
  string_too_long` (paso 2a). Para obtener resultados hubo que truncar a ciegas a 2000 caracteres, y
  eso eliminó los mercados (España/Francia) y los emails de pedido: el chunk "Order email" de
  BUD-2024-017 cae al puesto 21 (paso 3).
- **Causa probable:** `/search` trata la entrada del producto (una reunión) como si ya fuera una
  query. No hay ninguna capa entre la transcripción y el retriever; el límite de
  `SearchRequest.query` (`app/schemas.py:73`) es correcto para una query, no para una reunión.
- **Propuesta de solución:** un módulo *reformulador* que, con un LLM y salida estructurada, extraiga
  de la transcripción un `EstimationQuery` (funciones, tecnologías, sector, escala, país,
  restricciones) y componga a partir de él un texto de búsqueda corto. Mantener el límite de 2000
  chars en el retriever y aceptar la transcripción larga solo en el endpoint de estimación.

### Fallo 2 — Un único vector promedia necesidades distintas y ruido conversacional
- **Problema observado:** el vector del paso 1 resume cinco necesidades distintas y mucho ruido, y el
  ranking sale casi plano: 0.597–0.640, solo 0.043 entre el 1.º y el 5.º. Tres de las necesidades
  no tienen ningún chunk en el top-5: fidelización, panel con ventas y emails. Eso pasa aunque
  existen *Merchant dashboard* (BUD-2024-003) y *Admin page* (BUD-2024-017).
- **Causa probable:** `semantic_search` embebe la consulta tal cual (`app/retriever.py:19-26`): una
  reunión en español, con relleno conversacional, contra un corpus de componentes escritos en inglés
  y en lenguaje técnico. Un componente del corpus describe *una* función; la consulta describe
  *cinco* a la vez.
- **Propuesta de solución:** descomponer la consulta en una sub-consulta por función extraída
  ("card checkout for small online shop", "loyalty points program", "sales and stock dashboard"…),
  redactada en el idioma y el registro del corpus. Recuperar por sub-consulta y fusionar los
  resultados.

### Fallo 3 — Sin umbral de calidad ni soft-fail: siempre devuelve k resultados
- **Problema observado:** los cinco chunks se devuelven con la misma autoridad, aunque todos están
  peor que las consultas de la Sesión 08 (≈ 0.41–0.60). Con un umbral de 0.6, como el que propone
  el curso, solo sobreviviría el 1.º. La fidelización por puntos no tiene ninguna referencia en el
  corpus, y aun así el sistema no lo señala de ninguna forma.
- **Causa probable:** `nearest_chunks` hace `ORDER BY embedding <=> q LIMIT k` sin cláusula de
  distancia (`app/store.py:44-61`), y la respuesta no tiene ningún campo de confianza.
- **Propuesta de solución:** un umbral de distancia calibrado con el histograma de distancias del
  corpus (punto de partida ≈ 0.6) y soft-fail explícito: lista vacía, o la lista recortada junto
  con `low_confidence: true` por sub-consulta. Así, el generador puede decir "no hay precedente para
  fidelización" en lugar de estimarla con chunks ajenos.

### Fallo 4 — Un solo presupuesto monopoliza el top-k y deja fuera el análogo correcto
- **Problema observado:** 4 de 5 chunks son de BUD-2024-005, una tienda headless empresarial con
  recomendaciones; con k=10, BUD-005 y BUD-017 ocupan 4 posiciones cada uno. El chunk de
  recomendaciones (puesto 4) entra sin que Rubén las haya pedido. El análogo por escala,
  BUD-2024-017 (*Bare-bones e-commerce MVP*, 160 h), empieza en el puesto 6.
- **Causa probable:** el chunker antepone a cada componente la misma cabecera de proyecto
  (`[Project: …][Client sector … | Main tech …]`, `app/chunker.py:11`), así que los chunks hermanos se
  parecen entre sí y suben juntos. Además, el retriever ordena solo por distancia, sin ninguna
  diversidad por `budget_id`. Los chunks de BUD-017 son tickets de una línea, más pobres
  semánticamente, y pierden frente a descripciones largas.
- **Propuesta de solución:** diversificar los resultados: un máximo de N chunks por `budget_id` o
  MMR, y agrupar por presupuesto antes de pasar el contexto. Para que un chunk escueto no quede
  penalizado frente a uno largo, enriquecer su texto al ingerirlo.

### Fallo 5 — La escala del proyecto no es buscable ni filtrable
- **Problema observado:** el sector sale bien por casualidad (ecommerce en los cinco), pero la escala
  no. Rubén es una tienda familiar que "no quiere liarlo mucho"; el top-5 sugiere unas 460 h de
  arquitectura headless (140 + 150 + 60 + 110) frente a las 160 h del MVP análogo. Ningún chunk
  devuelto informa del tamaño total de su proyecto.
- **Causa probable:** la metadata de cada chunk (`app/chunker.py`) lleva las horas del componente,
  no el `total_estimated_hours` del presupuesto. `/search` no acepta filtros: el sector y el año
  solo viven en el JSONB, que el retriever nunca consulta.
- **Propuesta de solución:** añadir a la metadata de cada chunk el total del proyecto y una banda de
  escala (small/medium/large). Exponer filtros opcionales en el retriever (sector, escala, año,
  tecnología) mediante cláusulas `(:x IS NULL OR …)` sobre el JSONB con índice GIN, y alimentar esos
  filtros con los campos que extrae el reformulador (Fallo 1).

### Otros
- **No hay generación ni citas.** Lo implementado acaba en una lista de chunks (sección 1): nadie
  ensambla el contexto ni produce una estimación trazable con fuentes.
- **El 422 devuelve la entrada completa** en `detail[].input`: en producción, cada error reenviaría
  la transcripción del cliente, con sus datos personales, a quien llame y a los logs.
- **Sin autenticación ni rate limiting** en `/search` ni en `/embeddings/ingest`, y sin
  `request_id` para correlacionar las etapas.
- **Latencia:** 954 ms por búsqueda, dominada por la llamada síncrona de embeddings. Si la consulta
  se descompone en N sub-consultas (Fallo 2), conviene embeberlas en un solo batch.

---

## 4. Propuesta de evolución arquitectónica

Lo nuevo va en verde con ★; lo existente queda en gris.

```mermaid
flowchart TB
    subgraph FE["Frontend"]
        web["★ Web del consultor<br/>sube transcripción, ve estimación con fuentes"]
    end
    subgraph BE["Backend de negocio"]
        biz["★ API de negocio<br/>proyectos, clientes, historial de estimaciones<br/>cliente HTTP del servicio IA con API key"]
    end
    subgraph AI["Servicio IA"]
        direction TB
        gw["★ Capa de acceso<br/>API keys distintas retrieval/estimate · rate limit · idempotency-key · request_id"]
        estAPI["★ POST /v1/estimate<br/>transcript ≤ 50 000 chars"]
        retAPI["★ POST /v1/retrieval<br/>(evolución de /search: query ≤ 2000 + filtros)"]
        reform["★ Reformulador<br/>LLM con salida estructurada → EstimationQuery<br/>+ sub-consultas por función (en inglés)"]
        retr["★ Retriever v2<br/>batch de embeddings por sub-consulta · filtros JSONB<br/>umbral de distancia · diversidad por budget_id<br/>soft-fail low_confidence"]
        asm["★ Ensamblador de contexto<br/>bloques &lt;source id sector year distance&gt;<br/>agrupados por presupuesto · presupuesto de tokens"]
        gen["★ Generador<br/>prompt con grounding · esquema Estimate<br/>confidence=insufficient · citas obligatorias"]
        val["★ Validador de citas<br/>toda cita existe en el contexto · 1 reintento"]
        store["store.py · nearest_chunks"]
        ingest["Pipeline de ingesta<br/>chunker ★ + total del proyecto y banda de escala"]
    end
    pg[("Postgres + pgvector")]
    llm(["OpenAI: embeddings + LLM"])

    web -->|transcripción| biz -->|transcript + idempotency-key| gw --> estAPI
    biz -.->|búsqueda directa| gw --> retAPI --> retr
    estAPI -->|transcripción| reform -->|EstimationQuery + sub-consultas| retr
    retr -->|chunks filtrados + low_confidence| asm -->|contexto ordenado y citable| gen --> val
    val -->|Estimate + sources| biz
    retr --> store --> pg
    ingest --> pg
    reform --> llm
    retr --> llm
    gen --> llm

    classDef new fill:#d9f7d9,stroke:#2e7d32,color:#000
    classDef old fill:#eeeeee,stroke:#888,color:#000
    class web,biz,gw,estAPI,retAPI,reform,retr,asm,gen,val new
    class store,ingest old
```

El **reformulador** convierte la transcripción en un `EstimationQuery` (funciones, sector, escala,
país, restricciones) y en una sub-consulta por función. El **retriever v2** recibe esas sub-consultas
y filtros, aplica umbral y diversidad, y devuelve chunks con `distance` y `low_confidence` por función.
El **ensamblador** los agrupa por presupuesto en bloques `<source>` con la metadata citable, dentro de
un presupuesto de tokens. El **generador** produce un `Estimate` que cita esos `source id`, o declara
`insufficient` cuando una función no tiene evidencia. El **validador** rechaza citas inexistentes y
reintenta una vez. La **capa de acceso** separa retrieval (barato, límite alto) de estimate (caro,
límite bajo, idempotente). La pieza más crítica es el **reformulador**: sin ella la entrada real ni
siquiera se acepta (422), y cada fallo aguas abajo (vector promedio, escala perdida, filtros sin
valores) nace de buscar con la reunión en bruto en lugar de con lo que el cliente pide.

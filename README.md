# Umbral (Qwen3-1.7B fine-tuneado) en KServe sobre GKE, solo CPU

Despliegue de nuestro propio modelo fine-tuneado como `InferenceService` de KServe
(`kserve-huggingfaceserver`, `--backend=huggingface`) en un clúster GKE Autopilot sin GPU,
automatizado con GitHub Actions.

**Equipo:** Bernardo Ordás Cernadas, Javier Viseras Comín, Victoria Guillén de la Torre y Gloria Vidal-Quadras Fuertes

**Memoria completa:** [docs/Memoria_Proyecto_Final_LLM_GKE_CPU.pdf](docs/Memoria_Proyecto_Final_LLM_GKE_CPU.pdf)

## 1. Modelo

- **Modelo desplegado:** [berordas/umbral-qwen3-1.7b-agent-sft-merged](https://huggingface.co/berordas/umbral-qwen3-1.7b-agent-sft-merged) (pesos fusionados + tokenizador, 3,46 GB en `bfloat16`).
- **Adaptador de origen:** [berordas/umbral-qwen3-1.7b-agent-sft-lora](https://huggingface.co/berordas/umbral-qwen3-1.7b-agent-sft-lora).
- **Entrenamiento:** Umbral es un agente ReAct de análisis de inversión en vivienda para alquilar en España (rentabilidades, impuestos, renta legal, "palancas" legales). Base `Qwen/Qwen3-1.7B` con LoRA (r=16, alpha=32, en todas las proyecciones de atención y MLP): primero una fase de GRPO y después SFT con 343 turnos de 103 trazas ReAct aprobadas por un verificador y un auditor (2 épocas, lr 1e-4), sin modo *thinking*. El modelo responde con `Thought:` y llamadas `<tool_call>` a 15 herramientas (`record_property`, `analyze_property`, `final_answer`…).
- **Fusión:** en Google Colab con `PeftModel.from_pretrained(...).merge_and_unload()` y `push_to_hub`. El `config.json` y el tokenizador se tomaron de `Qwen/Qwen3-1.7B` (el LoRA no los modifica) para que el servidor, con `transformers` 4.5x, los lea en su formato, y se añadió la plantilla de chat del adaptador.

## 2. Estructura del repositorio

| Fichero | Contenido |
|---|---|
| `k8s/InferenceService.yaml` | Manifiesto final del modelo (CPU) |
| `k8s/Secret.yaml` | Plantilla del Secret con un valor de ejemplo (el real lo crea el workflow) |
| `.github/workflows/deploy.yml` | Autentica en GCP, crea el Secret `hf-secret` desde `secrets.HF_TOKEN` y aplica el manifiesto |
| `scripts/test_umbral.py` | Prueba de inferencia del agente con métricas de latencia y tokens/s |
| `scripts/umbral_tools.json` | Definiciones de las herramientas del agente, tal como se usaron en el entrenamiento |
| `docs/Memoria_Proyecto_Final_LLM_GKE_CPU.pdf` | Memoria completa del proyecto |

Secrets del repositorio: `GCP_SA_KEY`, `HF_TOKEN`, `GKE_CLUSTER` (`td-kserve-cluster`) y `GKE_REGION` (`us-central1`).

## 3. Cambios en el InferenceService

```yaml
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    timeout: 600
    model:
      modelFormat:
        name: huggingface
      runtimeVersion: v0.15.2
      args:
        - --model_name=umbral
        - --model_id=berordas/umbral-qwen3-1.7b-agent-sft-merged
        - --backend=huggingface
        - --dtype=float32
        - --max_model_len=8192
      resources:          # requests = limits
        cpu: "3"
        memory: "16Gi"
        ephemeral-storage: "8Gi"
      readinessProbe:     # /v2/health/ready, hasta ~15 min de margen
      livenessProbe:      # /v2/health/live, empieza a los 15 min
```

- Sin ninguna petición de `nvidia.com/gpu`.
- `runtimeVersion: v0.15.2`: la imagen de KServe v0.14 trae `transformers` 4.43, que no reconoce la arquitectura Qwen3 (requiere 4.51 o superior).
- `serving.knative.dev/progress-deadline: "1800s"`: margen para crear el nodo, descargar la imagen y cargar el modelo.
- El namespace `kserve-test` usa una ComputeClass (`e2-highmem-4`, 4 vCPU y 32 GB, disco `pd-balanced` de 40 GB) para respetar las cuotas de la cuenta de prueba.

## 4. Evidencias de despliegue

```
$ kubectl get isvc -n kserve-test
NAME           URL                                                      READY   LATEST   LATESTREADYREVISION
umbral-qwen3   http://umbral-qwen3.kserve-test.35.254.231.51.sslip.io   True    100      umbral-qwen3-predictor-00002
```

```
$ kubectl logs ... -c kserve-container
kserve INFO [__main__.py:load_model():262] Loading generative model for task 'text_generation' in torch.float32
kserve INFO [server.py:start():161] Starting uvicorn with 1 workers
uvicorn.error INFO:     Uvicorn running on http://0.0.0.0:8080
uvicorn.access INFO:    "GET /v2/health/ready HTTP/1.1" 200 OK
```

El modelo cargó en 40 s y el pod de la primera revisión estuvo 10 horas en `2/2 Running` sin ningún reinicio.

```
$ kubectl top pod -n kserve-test
NAME                                                       CPU(cores)   MEMORY(bytes)
umbral-qwen3-predictor-00001-deployment-5c9f4d4586-csxwk   4m           7321Mi     # en reposo
umbral-qwen3-predictor-00001-deployment-5c9f4d4586-csxwk   1998m        7378Mi     # generando
umbral-qwen3-predictor-00002-deployment-66bc9b77f4-5vf4p   5m           10076Mi    # en reposo, tras un prompt de ~5.000 tokens
```

El consumo se siguió también con un dashboard de Cloud Monitoring (`kubernetes.io/container/cpu/core_usage_time` y `memory/used_bytes`, filtrados por `namespace_name=kserve-test` y `container_name=kserve-container`).

## 5. Evidencia de inferencia

### Endpoint OpenAI

```bash
export INGRESS_HOST=$(kubectl -n istio-system get service istio-ingressgateway -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
export SERVICE_HOSTNAME=$(kubectl get isvc umbral-qwen3 -n kserve-test -o jsonpath='{.status.url}' | cut -d "/" -f 3)
curl -s -H "Host: ${SERVICE_HOSTNAME}" http://${INGRESS_HOST}/openai/v1/models | jq     # -> "id": "umbral"
```

### Comportamiento del agente (`python3 scripts/test_umbral.py`)

El script envía a `/openai/v1/completions` el prompt con el mismo formato que en el entrenamiento (prompt de sistema del agente, expediente, herramientas en el formato nativo de Qwen3 y bloque `<think>` vacío) con un piso que no estaba en los datos:

> Piso de segunda mano en Valencia por 180.000 €, al contado. Lo alquilaría por 850 € al mes; IBI 300 € al año, comunidad 60 € al mes y seguro 150 € al año. ¿Qué rentabilidad neta saco?

Respuesta del modelo:

```
Thought: The user provided information about a property in Valencia: price is 180,000 €, monthly rent is 850 €,
IBI is 300 €, community monthly fee is 60 €, and insurance is 150 €. I need to analyze the property to calculate
the net yield. I will call the analyze_property function with the property_id P1.

<tool_call>
{"name": "analyze_property", "arguments": {"property_id": "P1"}}
</tool_call>
```

| Tokens de prompt | Tokens generados | Latencia | Velocidad | finish_reason |
|---|---|---|---|---|
| 2.883 | 108 | 164,2 s | 0,66 tokens/s | `stop` |

El modelo sigue exactamente el comportamiento aprendido: un `Thought:` con los datos del usuario, ningún cálculo propio y la delegación de la cifra en la herramienta `analyze_property`, con el id del piso que ya está en el expediente. Termina por sí mismo (`stop`) al cerrar la llamada.

Como contraste, la misma pregunta enviada a `/openai/v1/chat/completions` sin prompt de sistema ni herramientas activa el modo *thinking* por defecto de Qwen3: el modelo razona en inglés y agota los 256 tokens sin responder (45 + 256 tokens en ~99 s, unos 2,5 tokens/s).

## 6. Análisis técnico

- **`--dtype=float32`:** en CPU, `float16` falla en PyTorch (`addmm_impl_cpu_` sin soporte para `Half`). En `float32`, 1,7B parámetros ocupan unos 6,8 GB, coherente con los 7,3 GiB del pod en reposo.
- **`--max_model_len=8192`:** los ejemplos de entrenamiento tenían 6.754 tokens de media, y el prompt con las 15 herramientas supera los 5.000, así que 2048 o 4096 se quedan cortos. La caché KV crece de forma lineal; la memoria sí sube al procesar prompts largos (de 7,3 a 10 GiB tras un prompt de ~5.000 tokens).
- **CPU 3 y 16 Gi (requests = limits):** el nodo `e2-highmem-4` no ofrece sus 4 vCPU completas (sistema, daemonsets y `queue-proxy`). Con 16 Gi hay margen sobre los ~10 GiB de pico observados, sin `OOMKilled`.
- **Probes y timeouts:** la *readiness* comprueba `/v2/health/ready` cada 10 s y la *liveness* empieza a los 15 min, para no matar el pod mientras carga; `timeout: 600` evita que Knative corte a los 300 s las peticiones con prompts largos.
- **Latencia en CPU:** la generación es de unos 2,5 tokens/s, limitada por leer los 6,8 GB de pesos en cada token (la CPU se queda en ~2 de los 3 núcleos). En el agente domina el prompt: unos 120 s para procesar 2.883 tokens (~24 tokens/s) frente a ~45 s para generar 108. Con las 15 herramientas (más de 5.000 tokens), una sola llamada superó los 10 minutos.
- **Conclusión:** el despliegue en CPU es estable y válido para demostrar el modelo, pero un agente ReAct (hasta 8 llamadas, cada una con miles de tokens de contexto) no es usable en CPU; necesitaría GPU con vLLM o, en CPU, cuantización (`int8`/`bfloat16` en CPUs con AMX) y prompts más cortos.

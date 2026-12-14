# Enmienda v3: auditorías LLM para ejecución exploratoria autónoma

Autorizada expresamente por el usuario el 10/12/2026. Sustituye la obligación
de intervención humana; no se presenta como validación humana o clínica.
Las copias anteriores y sus hashes están en
`revisions/20261210_llm_audit_v3/before/`; `change.json` enlaza antes/después.
No se editan manifests, recibos ni estados históricos del supervisor.

Dos checkpoints locales fijados: Qwen3-1.7B, revisión
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, y
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), revisión
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
Cada modelo recibe su propia rúbrica fija, el texto y la propuesta si procede;
nunca etiquetas, scores, identidad real ni las respuestas del otro auditor.
Sesiones, prompts, firmas y cachés separados; generación greedy y esquema
restringido antes de elegir tokens. Los prompts literales están en `audits.py` y
su hash queda firmado antes de ejecutar. Compartir familia/preentrenamiento puede
correlacionar errores: independencia de contexto no prueba independencia estadística.

P01 revisa las mismas 376 muestras, sin alterar su CSV original: 100 retenidas,
100 exclusiones amplias, 100 MBTI restaurables y 76 sospechosas. No se incluye
texto test. Ambos emiten apoyo, revelación personal Big Five, duda, confianza
declarada y razón categórica. Se guardan los 752 votos, acuerdo por decisión,
kappa de Cohen descriptivo, discrepancias y casos dudosos con texto local.
El recibo enviado al analista del supervisor contiene hashes y agregados, sin texto.

Solo consenso favorable sin revelación, duda ni confianza baja admite evidencia.
Los desacuerdos no requieren arbitraje: se conservan y no se admiten. La tasa
de consenso conservador se informa sobre toda la muestra, sin excluir casos
difíciles del denominador. Nunca se llama precisión humana ni probabilidad calibrada.
Umbrales originales: P01 >=.95; P02/P08/P09a >=.90. P04 informa por familia.
Un fallo de calidad aplica el fallback de rama ya previsto: C1 inválido conserva
C0, MBTI inválido conserva M0, evidencia inválida conserva E0, respuestas inválidas
conservan Q0. No se retoca el prompt para superar un umbral. Un acuerdo alto de
ambos modelos sobre revelación inequívoca en C0 dispara la parada por posible
leakage; no constituye una confirmación humana.

Las auditorías P02, P04, P08 y P09a usan el mismo mecanismo, muestras train por
hash y tamaños originales. La revisión humana posterior es opcional y no bloquea
ninguna tarea. Puede motivar un estudio futuro, nunca cambiar retrospectivamente
la selección ni convertir las métricas externas actuales en confirmatorias.

Todo el coste de auditoría se descuenta del sobre LLM de P08 y del presupuesto
global acumulado; no se aumenta ninguna cota. Se conserva el supervisor existente,
sus revisiones Codex, los cinco folds externos, las máscaras, la CV interna de
tres folds, el aislamiento de todo ajuste y la inaccesibilidad de etiquetas test.
Las respuestas de cuestionarios siguen sin recibir etiquetas de ningún split.

{{- define "pai.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 50 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 50 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "pai.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{- define "pai.selector" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "pai.image" -}}
{{- printf "%s:%s" .Values.image.repository .Values.image.tag -}}
{{- end -}}

{{- define "pai.storageSecret" -}}
{{- .Values.storage.existingSecret | default (printf "%s-storage" (include "pai.fullname" .)) -}}
{{- end -}}

{{- define "pai.s3Endpoint" -}}
{{- if eq .Values.storage.mode "seaweedfs" -}}
{{- printf "http://%s-s3.%s.svc:8333" (include "pai.fullname" .) .Release.Namespace -}}
{{- else if eq .Values.storage.mode "external" -}}
{{- .Values.storage.external.endpoint -}}
{{- else -}}
{{- fail (printf "storage.mode must be seaweedfs or external, not %q" .Values.storage.mode) -}}
{{- end -}}
{{- end -}}

{{- define "pai.temporalAddress" -}}
{{- if eq .Values.temporal.mode "dev" -}}
{{- printf "%s-temporal.%s.svc:7233" (include "pai.fullname" .) .Release.Namespace -}}
{{- else if eq .Values.temporal.mode "external" -}}
{{- required "temporal.external.address is required when temporal.mode=external" .Values.temporal.external.address -}}
{{- else -}}
{{- fail (printf "temporal.mode must be dev or external, not %q" .Values.temporal.mode) -}}
{{- end -}}
{{- end -}}

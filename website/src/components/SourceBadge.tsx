export function SourceBadge({
  kind,
  note,
}: {
  kind: string;
  note?: string;
}) {
  return (
    <span className="chip warn" title={note}>
      来源 · {kind}
      {note ? ` · ${note}` : ''}
    </span>
  );
}

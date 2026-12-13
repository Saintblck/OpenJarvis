import { useState, useEffect, useCallback } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { AlertTriangle, Clock, FolderKanban, Sparkles } from 'lucide-react';
import { fetchHubToday, type HubTodayData, type HubTask, type HubProject } from '../lib/api';

function formatDeadline(iso: string | null): string {
  if (!iso) return '';
  return new Date(iso).toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' });
}

function NextTaskCard({ task }: { task: HubTask | null }) {
  return (
    <div className="hud-panel p-6">
      <h3 className="hud-label flex items-center gap-2 mb-2">
        <Sparkles size={12} style={{ color: 'var(--color-accent)' }} />
        Next Task
      </h3>
      {task ? (
        <>
          <div className="text-base font-semibold mb-1" style={{ color: 'var(--color-text)' }}>
            {task.title}
          </div>
          <div className="text-xs flex items-center gap-3" style={{ color: 'var(--color-text-tertiary)' }}>
            <span>{task.duration_minutes}m</span>
            {task.deadline && <span>due {formatDeadline(task.deadline)}</span>}
            <span className="capitalize">{task.priority}</span>
          </div>
        </>
      ) : (
        <p className="text-sm" style={{ color: 'var(--color-text-tertiary)' }}>Nothing scheduled - clear.</p>
      )}
    </div>
  );
}

function NeedsAttention({ flags }: { flags: string[] }) {
  if (!flags.length) return null;
  return (
    <div className="hud-panel p-6" style={{ borderColor: 'var(--color-warning)' }}>
      <h3 className="hud-label flex items-center gap-2 mb-3" style={{ color: 'var(--color-warning)' }}>
        <AlertTriangle size={12} />
        Needs Attention
      </h3>
      <ul className="space-y-1.5">
        {flags.map((flag, i) => (
          <li key={i} className="text-sm" style={{ color: 'var(--color-text)' }}>
            {flag}
          </li>
        ))}
      </ul>
    </div>
  );
}

function ScheduledTasks({ tasks }: { tasks: HubTask[] }) {
  return (
    <div className="hud-panel p-6">
      <h3 className="hud-label flex items-center gap-2 mb-3">
        <Clock size={12} style={{ color: 'var(--color-accent)' }} />
        Scheduled
      </h3>
      {tasks.length === 0 ? (
        <p className="text-sm" style={{ color: 'var(--color-text-tertiary)' }}>Nothing else scheduled.</p>
      ) : (
        <ul className="divide-y" style={{ borderColor: 'var(--color-border)' }}>
          {tasks.map((task) => (
            <li key={task.id} className="py-2 flex items-center justify-between gap-3">
              <span className="text-sm truncate" style={{ color: 'var(--color-text)' }}>{task.title}</span>
              <span className="text-xs whitespace-nowrap" style={{ color: 'var(--color-text-tertiary)' }}>
                {task.duration_minutes}m{task.deadline ? ` · due ${formatDeadline(task.deadline)}` : ''}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Projects({ projects }: { projects: HubProject[] }) {
  if (!projects.length) return null;
  return (
    <div className="hud-panel p-6">
      <h3 className="hud-label flex items-center gap-2 mb-3">
        <FolderKanban size={12} style={{ color: 'var(--color-accent)' }} />
        Projects
      </h3>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {projects.map((project) => (
          <a
            key={project.name}
            href={project.url}
            target="_blank"
            rel="noreferrer"
            className="p-3 rounded-lg block transition-colors"
            style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
          >
            <div className="text-sm font-medium mb-1" style={{ color: 'var(--color-text)' }}>{project.name}</div>
            <div className="text-xs flex items-center justify-between" style={{ color: 'var(--color-text-tertiary)' }}>
              <span>{project.status ?? 'No status'}</span>
              <span>{project.tasks_open} open · {project.tasks_done} done</span>
            </div>
          </a>
        ))}
      </div>
    </div>
  );
}

export function DashboardPage() {
  const [data, setData] = useState<HubTodayData | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    try {
      const result = await fetchHubToday();
      setData(result);
    } catch {
      setData({ ok: false, error: 'Cannot reach the server' });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const interval = setInterval(load, 60_000);
    return () => clearInterval(interval);
  }, [load]);

  const stamp = new Date().toLocaleDateString(undefined, {
    weekday: 'long',
    day: 'numeric',
    month: 'long',
  });

  const scheduled = data?.list_tasks?.scheduled ?? [];
  const active = scheduled.filter((t) => t.status !== 'done' && t.status !== 'pushed');
  const [nextTask, ...rest] = active;
  const flags = data?.get_latest_brief?.flags ?? [];
  const brief = data?.get_latest_brief?.body_markdown ?? '';
  const projects = data?.list_projects?.projects ?? [];

  return (
    <div className="flex-1 overflow-y-auto px-6 py-10">
      <div className="max-w-5xl mx-auto">
        <header className="mb-6">
          <h1 className="text-lg font-semibold" style={{ color: 'var(--color-text)' }}>
            Dashboard
          </h1>
          <p className="text-sm mt-1" style={{ color: 'var(--color-text-secondary)' }}>{stamp}</p>
        </header>

        {loading && (
          <div className="text-sm" style={{ color: 'var(--color-text-tertiary)' }}>Loading today…</div>
        )}

        {!loading && data && !data.ok && (
          <div className="hud-panel p-6">
            <p className="text-sm" style={{ color: 'var(--color-text-tertiary)' }}>
              Hub unavailable{data.error ? `: ${data.error}` : ''}.
            </p>
          </div>
        )}

        {!loading && data?.ok && (
          <div className="space-y-4">
            <NeedsAttention flags={flags} />

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <NextTaskCard task={nextTask ?? null} />
              <ScheduledTasks tasks={rest} />
            </div>

            {brief && (
              <div className="hud-panel p-6">
                <h3 className="hud-label mb-3">Today's Brief</h3>
                <div className="prose max-w-none text-sm">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{brief}</ReactMarkdown>
                </div>
              </div>
            )}

            <Projects projects={projects} />
          </div>
        )}
      </div>
    </div>
  );
}

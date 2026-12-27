"""Generation jobs owned by one running MCP server process."""
import asyncio
import contextlib
import copy
import uuid
import time
import asset_core as core
import joblog
import studio


class GenerationJobs:
    def __init__(self, run_item, session=None, persist=False):
        self.persist = persist and joblog.enabled()
        """session(inputs) is an async context held for a whole job, e.g. to reserve the GPU once."""
        self.run_item = run_item
        self._session = session or (lambda inputs: contextlib.nullcontext())
        self._tasks = {}
        self._jobs = {}
        self._starting = None  # job whose session is being entered
        self._lock = asyncio.Lock()

    def save(self, report):
        if self.persist:
            fields = ("index","file","seed","status","model","width","height")
            items = [{k:v for k,v in r.items() if k in fields} for r in report["results"]]
            data = dict(report,results=items,updated=time.time())
            data.pop("error",None)
            core.atomic(studio.folder("batches",report["job_id"])/"batch.json",data)

    def submit(self, jobs, export_dir=None, export_format="PNG", timeout_per_image=None):
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("jobs must be a non-empty list")
        for item in jobs:
            if not isinstance(item, dict):
                raise ValueError("each job item must be a dict")
        job_id = uuid.uuid4().hex
        report = {
            "job_id": job_id,
            "status": "queued",
            "total": len(jobs),
            "finished": 0,
            "current_index": None,
            "cancel_requested": False,
            "results": [],
            "lifetime": "MCP server process; not persisted across restart"
        }
        if self.persist:
            report["lifetime"]="Status retained across restarts. Unfinished work requires reconciliation."
        self._jobs[job_id] = report
        self.save(report)
        inputs = copy.deepcopy(jobs)
        task = asyncio.create_task(self._worker(job_id, inputs, export_dir, export_format, timeout_per_image))
        self._tasks[job_id] = task
        return self.status(job_id)

    def status(self, job_id):
        if self.persist and job_id not in self._jobs:
            path=studio.folder("batches",job_id)/"batch.json"
            if path.exists():
                report=studio.read(path)
                if report["status"] in ("queued","running","cancelling"):
                    report["status"]="check"
                    report["prompts"]=[j["id"] for j in joblog.jobs(200) if j.get("batch")==job_id]
                return report
        if job_id not in self._jobs:
            raise ValueError(f"Unknown job ID: {job_id}")
        return copy.deepcopy(self._jobs[job_id])

    def list_jobs(self):
        summaries = []
        for report in self._jobs.values():
            summary = {key: copy.deepcopy(value) for key, value in report.items() if key != "results"}
            summaries.append(summary)
        return summaries

    def cancel(self, job_id):
        if job_id not in self._jobs:
            raise ValueError(f"Unknown job ID: {job_id}")
        report = self._jobs[job_id]
        if report["status"] in ("completed", "completed_with_errors", "cancelled", "interrupted", "failed"):
            return copy.deepcopy(report)
        if report["status"] == "queued":
            report["status"] = "cancelled"
            report["cancel_requested"] = True
            if self._starting == job_id:   # stop waiting for the GPU
                self._tasks[job_id].cancel()
            return copy.deepcopy(report)
        if report["status"] != "cancelling":
            report["cancel_requested"] = True
            report["status"] = "cancelling"
        return copy.deepcopy(report)

    async def _worker(self, job_id, inputs, export_dir, export_format, timeout_per_image):
        report = self._jobs[job_id]
        token = joblog.BATCH.set(job_id)
        try:
            async with self._lock:
                if report["cancel_requested"]:
                    report["status"] = "cancelled"
                    return
                self._starting = job_id
                async with self._session(inputs):
                    self._starting = None
                    report["status"] = "running"
                    for index, item in enumerate(inputs):
                        if report["cancel_requested"]:
                            break
                        report["current_index"] = index
                        self.save(report)
                        try:
                            result = await self.run_item(item, index, export_dir, export_format, timeout_per_image)
                        except Exception as e:
                            result = {"status": "failed", "error": str(e), "file": None}
                        result["index"] = index
                        report["results"].append(result)
                        report["finished"] += 1
                    if report["cancel_requested"]:
                        report["status"] = "cancelled"
                    elif any(r.get("status") == "failed" for r in report["results"]):
                        report["status"] = "completed_with_errors"
                    else:
                        report["status"] = "completed"
        except asyncio.CancelledError:
            if report["status"] == "cancelled":   # by cancel(), before anything was generated
                return
            report["status"] = "interrupted"
            raise
        except Exception as e:   # the session could not start, so nothing was generated
            if report["status"] == "queued":
                report["status"] = "failed"
            report["error"] = str(e)
        finally:
            report["current_index"] = None
            if self._starting == job_id:
                self._starting = None
            self._tasks.pop(job_id, None)
            joblog.BATCH.reset(token)
            self.save(report)

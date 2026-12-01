# Operator builds/reviews this image once; the study only runs an existing digest.
FROM python:3.12-slim
RUN pip install --no-cache-dir evalplus==0.3.1
COPY evaluator.py supervisor.py /opt/study/
RUN chmod 0555 /opt/study/*.py
LABEL csci5540.evaluator="evalplus-0.3.1-supervised-v2"
USER 65534:65534
WORKDIR /tmp
ENV HOME=/tmp XDG_CACHE_HOME=/tmp/cache
ENTRYPOINT ["python", "-I", "/opt/study/supervisor.py"]
CMD []

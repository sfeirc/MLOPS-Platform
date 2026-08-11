# Security policy

Report vulnerabilities privately to the repository owner rather than opening a public issue.
This reference implementation handles synthetic data only. Do not submit credentials, real
customer records, or production artifacts.

CI runs dependency auditing and Bandit analysis. Containers run as UID 10001 with a read-only
root filesystem, dropped capabilities, and `no-new-privileges`. These controls reduce risk but
do not constitute a completed threat model, penetration test, or compliance certification.


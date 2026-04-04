# security policy

## supported versions

| version | supported |
|---------|-----------|
| 1.x     | ✅        |
| < 1.0   | ❌        |

## reporting a vulnerability

**do not report security vulnerabilities through public github issues.**

instead, please report them privately:

1. email the team lead directly
2. include detailed description of the vulnerability
3. provide steps to reproduce if possible
4. allow 48 hours for initial response

## security measures

this project implements the following security measures:

### code security
- codeql static analysis on all pull requests
- dependabot automatic dependency updates
- pre-commit hooks for secret detection
- mandatory code review before merge

### data security
- all processing occurs locally on device
- no external data transmission
- no persistent storage of video data
- explicit user consent required

### dependency security
- pinned dependency versions
- regular security audits
- automated vulnerability scanning

## acknowledgments

we appreciate responsible disclosure and will acknowledge contributors who report valid security issues.

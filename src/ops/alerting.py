from __future__ import annotations

import logging
from typing import Optional, Dict
from pathlib import Path


def send_alert(message: str, slack_webhook: Optional[str] = None, email_config: Optional[Dict] = None) -> bool:
    logging.info('Alert: %s', message)
    sent = False
    if slack_webhook:
        try:
            import requests

            payload = {'text': message}
            resp = requests.post(slack_webhook, json=payload, timeout=5)
            logging.info('Slack webhook returned %s', resp.status_code)
            sent = resp.status_code in (200, 204)
        except Exception as exc:  # pragma: no cover - network
            logging.warning('Slack alert failed: %s', exc)
            sent = False
    elif email_config:
        try:
            import smtplib
            from email.message import EmailMessage

            msg = EmailMessage()
            msg.set_content(message)
            msg['Subject'] = email_config.get('subject', 'Model Drift Alert')
            msg['From'] = email_config['from']
            msg['To'] = ','.join(email_config['to'])

            server = smtplib.SMTP(email_config.get('smtp_host', 'localhost'), email_config.get('smtp_port', 25), timeout=10)
            if email_config.get('starttls'):
                server.starttls()
            if email_config.get('username'):
                server.login(email_config['username'], email_config['password'])
            server.send_message(msg)
            server.quit()
            sent = True
        except Exception as exc:  # pragma: no cover - network
            logging.warning('Email alert failed: %s', exc)
            sent = False
    else:
        try:
            p = Path('alerts.log')
            p.write_text(message + '\n', encoding='utf-8')
            sent = True
        except Exception as exc:  # pragma: no cover - disk
            logging.warning('Failed writing alert file: %s', exc)
            sent = False

    return bool(sent)

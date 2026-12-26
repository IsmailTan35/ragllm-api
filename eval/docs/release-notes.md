# Mavikuyu Firmware and Cloud Release Notes

## GW-500 firmware 4.2.0 (18 September 2026)

- Added support for up to 64 sensors per gateway, raised from the previous limit of 40.
- Added local buffering: if the internet connection drops, the gateway now keeps up to 72 hours of readings.
- Fixed a memory leak that forced a reboot roughly every 11 days.
- Known issue: the local web page may load slowly in the first minute after boot.

Gateways must be on version 3.8.5 or later before upgrading to 4.2.0. Older devices have to install 3.8.5 first.

## GW-500 firmware 4.1.3 (2 June 2026)

- Security fix for the local web interface, tracked as MK-SEC-2026-014. All customers should upgrade.
- Removed the legacy Telnet service.

## XR-2040 firmware 2.7.1 (30 July 2026)

- Battery drain in pairing mode fixed; devices no longer stay in pairing mode longer than 3 minutes.
- Temperature reading offset can now be adjusted between -3 and +3 degrees from the mobile app.
- PM2.5 fan now runs 20 percent quieter.

## XR-3100 firmware 5.0.0 (4 November 2026)

This is a major release with a breaking change: the Modbus register map was reorganised. Temperature moved from register 30001 to register 30101. Integrators must update their PLC configuration before upgrading. Rollback to 4.x is not possible once 5.0.0 is installed.

## Mavikuyu Cloud 2026.11

- New weekly summary report, sent every Monday at 07:00 local time.
- CSV export limit increased to 500,000 rows.
- API rate limit set to 120 requests per minute per token.
- The v1 REST API is deprecated and will be switched off on 30 June 2027.

## How to update firmware

1. Open the Cloud console and go to Devices.
2. Select the devices you want to update.
3. Choose Schedule update and pick a time window.
4. Keep the devices powered during the update. A gateway update takes about 6 minutes, a sensor update over radio about 25 minutes.

Updates for XR-2040 sensors are skipped automatically when the battery level is below 30 percent. Failed updates are retried twice before being reported in the event log.

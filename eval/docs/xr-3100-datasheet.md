# XR-3100 Industrial Environmental Monitor: Datasheet

The XR-3100 is a mains-powered environmental monitor for warehouses, production floors and cold storage. For offices and homes, the battery-powered XR-2040 is usually sufficient.

## Measurement ranges

- Temperature: -40 to 85 °C, accuracy ±0.2 °C
- Relative humidity: 0 to 100 %, accuracy ±2 points
- Carbon dioxide: 400 to 10000 ppm, accuracy ±40 ppm
- Carbon monoxide: 0 to 1000 ppm
- Particulate matter (PM10): 0 to 1000 µg/m³
- Noise level: 35 to 120 dB(A)

The default sampling interval is 30 seconds. It can be configured between 10 seconds and 15 minutes from the web console.

## Power and backup

The unit accepts 100 to 240 V AC, or 24 V DC through a terminal block. Maximum power draw is 7.5 W. An internal rechargeable backup battery keeps the device logging for 36 hours during a power cut. The backup battery is not user replaceable.

## Connectivity

The XR-3100 communicates over wired Ethernet or over the 868 MHz radio link to a GW-500 gateway. It also offers an RS-485 port that speaks Modbus RTU, using address 17 by default and a baud rate of 19200. Wi-Fi is available only with the optional MK-WF02 expansion card.

## Local storage

If the network is unavailable, up to 90 days of readings are kept in internal memory and uploaded automatically when the connection returns. When memory is full, the oldest records are overwritten first.

## Alarms

Two relay outputs (dry contact, rated 2 A at 30 V DC) can drive a siren or a ventilation fan. A built-in buzzer sounds at 85 dB. Alarm thresholds are set per channel, and each alarm can have a delay of 0 to 600 seconds to avoid false triggers from short spikes.

## Enclosure

The housing is rated IP65 and is made of flame-retardant polycarbonate. Dimensions are 180 x 130 x 60 mm and the weight is 720 grams. Mounting options include wall screws, a DIN rail adapter (part number MK-DIN35) and a pole clamp.

## Certification and calibration

Each unit ships with a factory calibration certificate valid for 12 months. Annual recalibration can be performed on site with the MK-CAL-KIT, which contains a reference gas canister and a flow adapter. The carbon monoxide cell should be replaced every 5 years.

## Ordering codes

- MK-XR3100-E: Ethernet model
- MK-XR3100-R: radio model
- MK-XR3100-CS: cold storage variant with heated condensation guard

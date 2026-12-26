# GW-500 Gateway Installation Guide

The GW-500 gateway collects readings from Mavikuyu sensors over the 868 MHz radio link and forwards them to Mavikuyu Cloud.

## Before you start

You need the gateway, the supplied 12 V / 1 A power adapter, an Ethernet cable and an account on Mavikuyu Cloud. The network must allow outbound TCP traffic on port 8883. No inbound ports need to be opened.

## Choosing a location

Place the gateway near the centre of the area you want to cover, at least 2 metres above the floor. Keep it away from metal cabinets, electrical panels and microwave ovens. One gateway supports up to 64 sensors. For larger sites, add a second gateway and assign each sensor to only one of them.

## Installation steps

1. Screw the two antennas onto the back of the gateway until finger tight.
2. Connect the Ethernet cable to the port labelled WAN.
3. Plug in the power adapter. The status LED turns orange while the device boots, which takes about 90 seconds.
4. Wait for the status LED to turn solid white.
5. Open the address http://gw500.local in a browser on the same network.
6. Sign in with the user name admin and the serial-specific password printed on the label under the device.
7. Change the password when prompted.
8. Enter the 8-character claim code from the label in the Cloud console under Devices, then Add gateway.

## Adding sensors

Press and hold the Pair button on the gateway for 3 seconds. The status LED starts blinking blue and the pairing window stays open for 2 minutes. Then put the sensor into pairing mode. Each successful pairing is confirmed by a short double blink.

## Status LED reference

- Solid white: connected to the cloud
- Blinking orange: network cable present but no IP address received
- Solid red: cloud authentication failed
- Blinking red: firmware update failed

## Troubleshooting

If the LED blinks orange for more than 5 minutes, check that DHCP is enabled on your router, or set a static address from the local web page. If it stays red, verify that the gateway clock is correct and that no firewall inspects TLS traffic on port 8883. Error code E-41 in the local log means the claim code was already used by another account; contact support to release the device.

## Factory reset

With the gateway powered on, hold the recessed Reset button with a paper clip for 12 seconds until all LEDs flash. A factory reset removes network settings and paired sensors. The claim code does not change.

## Backup connectivity

The optional LTE module MK-LTE4 fits into the side slot and takes over automatically if the wired connection is lost for more than 60 seconds.

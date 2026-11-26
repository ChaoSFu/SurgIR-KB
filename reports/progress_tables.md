| group | n | type | length | curvature | visual attr. | global img | part img |
|---|---|---|---|---|---|---|---|
| Aesculap [web] | 254 | 0.88 | 0.97 | 0.75 | 0.87 | 0.99 | 0.70 |
| KLS Martin [pdf_catalog] | 1274 | 1.00 | 0.78 | 0.00 | 0.01 | 0.82 | 0.27 |
| KLS Martin [web] | 65 | 0.77 | 0.75 | 0.29 | 0.45 | 0.88 | 0.52 |
| KLS Martin [web+pdf_catalog] | 124 | 0.99 | 0.98 | 0.38 | 0.57 | 0.96 | 0.82 |
| Sklar [web] | 265 | 0.84 | 0.67 | 0.60 | 0.63 | 0.68 | 0.00 |

| dataset / subset | in scope | FULL | PARTIAL | APPROX. | MISSING | UNVERIF. | OUT_OF_SCOPE | type cov. | spec cov. | global img | global photo | part img | discrim. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **ufg_sic** (all) | 95 | 21 | 22 | 46 | 1 | 5 | 0 | 0.75 | 0.45 | 0.44 | 0.26 | 0.26 | 0.44 |
| — eye_tray | 41 | 4 | 10 | 21 | 1 | 5 | 0 | 0.54 | 0.34 | 0.32 | 0.15 | 0.15 | 0.32 |
| — major_tray | 34 | 11 | 11 | 12 | 0 | 0 | 0 | 1.00 | 0.65 | 0.65 | 0.44 | 0.38 | 0.65 |
| — minor_tray | 38 | 15 | 6 | 17 | 0 | 0 | 0 | 0.87 | 0.55 | 0.55 | 0.39 | 0.42 | 0.55 |
| **hospi_tools** (all) | 383 | 18 | 20 | 29 | 273 | 43 | 23 | 0.11 | 0.10 | 0.09 | 0.07 | 0.07 | 0.10 |
| — General_Surgery | 37 | 11 | 12 | 13 | 0 | 1 | 1 | 0.76 | 0.62 | 0.54 | 0.32 | 0.35 | 0.62 |
| — Orthopaedics | 346 | 7 | 8 | 16 | 273 | 42 | 22 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 |

products {'products': 1982, 'manufacturers': {'Aesculap': 254, 'KLS Martin': 1463, 'Sklar': 265}} 
facts 11360 {'explicitly_documented': 11353, 'conflicting': 7} {'sku': 11282, 'type': 78}
types 97 multi-mfr 62 mapping conf {'medium': 757, 'high': 368, 'low': 794, 'null': 63}
images 1719 {'official_web_image': 445, 'official_pdf_embedded': 696, 'official_web_rendition': 538, 'official_pdf_render_crop': 40} {'global_illustration': 704, 'part_photo': 122, 'global_photo': 282, 'part_illustration': 567, 'unrelated': 14, 'technical_drawing': 21, 'dimension_diagram': 7, 'unknown': 2} {'ok': 1612, 'low_resolution': 107} shared 314 nd 253
parts 769 disc 1046 {'type_vs_type': 485, 'variant_vs_variant': 561} with diff 706
fetch {'fetch_log': 1827, 'latest': 1827, 'deferred': 0, 'blocked': 1} non2xx 0 deferred 0
validation 0 126 {'conflicts:warning': 7, 'image_sku_association:warning': 12, 'images:warning': 107}
typed products 1887 / 1982 | family-only 32 | unmapped 63

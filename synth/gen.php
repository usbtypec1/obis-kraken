<?php
// Port of yii\captcha\CaptchaAction::renderImageByGD with the server's
// settings (120x46). Usage: php gen.php <outdir> <count>
// Writes <outdir>/<code>_<n>.png.
const WIDTH = 120, HEIGHT = 46, PADDING = 2, OFFSET = -2;
const FORE = 0x2040A0, BACK = 0xFFFFFF;
$font = __DIR__ . '/SpicyRice.ttf';

function render(string $code, string $font) {
    $image = imagecreatetruecolor(WIDTH, HEIGHT);
    $back = imagecolorallocate($image, (BACK >> 16) & 255, (BACK >> 8) & 255, BACK & 255);
    imagefilledrectangle($image, 0, 0, WIDTH - 1, HEIGHT - 1, $back);
    $fore = imagecolorallocate($image, (FORE >> 16) & 255, (FORE >> 8) & 255, FORE & 255);
    $length = strlen($code);
    $box = imagettfbbox(30, 0, $font, $code);
    $w = $box[4] - $box[0] + OFFSET * ($length - 1);
    $h = $box[1] - $box[5];
    $scale = min((WIDTH - PADDING * 2) / $w, (HEIGHT - PADDING * 2) / $h);
    $x = 10;
    $y = round(HEIGHT * 27 / 40);
    for ($i = 0; $i < $length; ++$i) {
        $fontSize = (int) (random_int(26, 32) * $scale * 0.8);
        $angle = random_int(-10, 10);
        $box = imagettftext($image, $fontSize, $angle, $x, $y, $fore, $font, $code[$i]);
        $x = $box[2] + OFFSET;
    }
    return $image;
}

[$_, $out, $count] = $argv;
@mkdir($out, 0777, true);
for ($n = 0; $n < (int)$count; $n++) {
    $len = random_int(5, 6);
    $code = '';
    for ($i = 0; $i < $len; $i++) $code .= chr(random_int(97, 122));
    imagepng(render($code, $font), sprintf('%s/%s_%d.png', $out, $code, $n));
}

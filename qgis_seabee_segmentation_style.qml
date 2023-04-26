<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.18.0-Zürich" hasScaleBasedVisibilityFlag="0" minScale="1e+8" maxScale="0" styleCategories="AllStyleCategories">
  <flags>
    <Identifiable>1</Identifiable>
    <Removable>1</Removable>
    <Searchable>1</Searchable>
    <Private>0</Private>
  </flags>
  <temporal fetchMode="0" mode="0" enabled="0">
    <fixedRange>
      <start></start>
      <end></end>
    </fixedRange>
  </temporal>
  <customproperties>
    <property value="false" key="WMSBackgroundLayer"/>
    <property value="false" key="WMSPublishDataSourceUrl"/>
    <property value="0" key="embeddedWidgets/count"/>
    <property value="Value" key="identify/format"/>
  </customproperties>
  <pipe>
    <provider>
      <resampling zoomedOutResamplingMethod="nearestNeighbour" maxOversampling="2" zoomedInResamplingMethod="nearestNeighbour" enabled="false"/>
    </provider>
    <rasterrenderer nodataColor="" classificationMax="11" opacity="1" type="singlebandpseudocolor" alphaBand="-1" band="1" classificationMin="0">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>None</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Estimated</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <rastershader>
        <colorrampshader minimumValue="0" labelPrecision="0" clip="0" colorRampType="DISCRETE" maximumValue="11" classificationMode="1">
          <colorramp name="[source]" type="gradient">
            <Option type="Map">
              <Option name="color1" value="210,180,140,255" type="QString"/>
              <Option name="color2" value="255,165,0,255" type="QString"/>
              <Option name="discrete" value="0" type="QString"/>
              <Option name="rampType" value="gradient" type="QString"/>
              <Option name="stops" value="0.0909091;0,0,0,255:0.181818;124,79,0,255:0.272727;124,252,0,255:0.363636;255,0,0,255:0.454545;228,249,154,255:0.545455;211,211,211,255:0.636364;255,215,0,255:0.818182;255,0,255,255:0.909091;60,179,113,255" type="QString"/>
            </Option>
            <prop k="color1" v="210,180,140,255"/>
            <prop k="color2" v="255,165,0,255"/>
            <prop k="discrete" v="0"/>
            <prop k="rampType" v="gradient"/>
            <prop k="stops" v="0.0909091;0,0,0,255:0.181818;124,79,0,255:0.272727;124,252,0,255:0.363636;255,0,0,255:0.454545;228,249,154,255:0.545455;211,211,211,255:0.636364;255,215,0,255:0.818182;255,0,255,255:0.909091;60,179,113,255"/>
          </colorramp>
          <item value="0" label="&lt;= 0" color="#d2b48c" alpha="255"/>
          <item value="1" label="0 - 1" color="#000000" alpha="255"/>
          <item value="2" label="1 - 2" color="#7c4f00" alpha="255"/>
          <item value="3" label="2 - 3" color="#7cfc00" alpha="255"/>
          <item value="4" label="3 - 4" color="#ff0000" alpha="255"/>
          <item value="5" label="4 - 5" color="#e4f99a" alpha="255"/>
          <item value="6" label="5 - 6" color="#d3d3d3" alpha="255"/>
          <item value="7" label="6 - 7" color="#ffd700" alpha="255"/>
          <item value="9" label="7 - 9" color="#ff00ff" alpha="255"/>
          <item value="10" label="9 - 10" color="#3cb371" alpha="255"/>
          <item value="inf" label="> 10" color="#ffa500" alpha="255"/>
          <rampLegendSettings prefix="" suffix="" maximumLabel="" minimumLabel="" orientation="2" direction="0">
            <numericFormat id="basic">
              <Option type="Map">
                <Option name="decimal_separator" value="" type="QChar"/>
                <Option name="decimals" value="6" type="int"/>
                <Option name="rounding_type" value="0" type="int"/>
                <Option name="show_plus" value="false" type="bool"/>
                <Option name="show_thousand_separator" value="true" type="bool"/>
                <Option name="show_trailing_zeros" value="false" type="bool"/>
                <Option name="thousand_separator" value="" type="QChar"/>
              </Option>
            </numericFormat>
          </rampLegendSettings>
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
    <brightnesscontrast brightness="0" gamma="1" contrast="0"/>
    <huesaturation saturation="0" colorizeOn="0" colorizeRed="255" colorizeGreen="128" colorizeBlue="128" grayscaleMode="0" colorizeStrength="100"/>
    <rasterresampler maxOversampling="2"/>
    <resamplingStage>resamplingFilter</resamplingStage>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
